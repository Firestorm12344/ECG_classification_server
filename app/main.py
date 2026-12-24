import asyncio
import os
import time
from datetime import datetime, timedelta, timezone
from collections import deque
from typing import Deque

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .model_runner import ECGModelRunner, SAMPLE_COUNT


DASHBOARD_HTML = r"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Latencia del algoritmo ECG Sunqui</title>
  <style>
    :root { color-scheme: dark; --panel:#111827; --line:#334155; --cyan:#22d3ee; --green:#22c55e; --yellow:#facc15; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Segoe UI,Arial,sans-serif; background:#020617; color:#e2e8f0; }
    header { padding:18px 24px; border-bottom:1px solid #1e293b; display:flex; justify-content:space-between; align-items:center; }
    h1 { margin:0; font-size:20px; }
    main { max-width:1280px; margin:auto; padding:20px; }
    .grid { display:grid; grid-template-columns:repeat(4,minmax(160px,1fr)); gap:12px; }
    .card { background:var(--panel); border:1px solid #1e293b; border-radius:10px; padding:14px; }
    .label { color:#94a3b8; font-size:12px; text-transform:uppercase; }
    .value { margin-top:5px; font-size:28px; font-weight:700; }
    .plot-card { margin-top:12px; height:410px; position:relative; }
    canvas { width:100%; height:100%; }
    .status { display:flex; align-items:center; gap:8px; color:#94a3b8; }
    .dot { width:10px; height:10px; border-radius:50%; background:#ef4444; }
    .dot.live { background:var(--green); box-shadow:0 0 12px var(--green); }
    table { width:100%; border-collapse:collapse; margin-top:12px; }
    th,td { padding:8px; border-bottom:1px solid #1e293b; text-align:left; font-size:13px; }
    @media(max-width:800px){ .grid{grid-template-columns:repeat(2,1fr)} header{align-items:flex-start;gap:10px} }
  </style>
</head>
<body>
<header>
  <h1>Prueba de latencia — algoritmo ECG Sunqui</h1>
  <div class="status"><span id="dot" class="dot"></span><span id="status">Desconectado</span></div>
</header>
<main>
  <div class="grid">
    <div class="card"><div class="label">Inferencia media</div><div id="inferAvg" class="value">-</div></div>
    <div class="card"><div class="label">Inferencia mínima</div><div id="inferMin" class="value">-</div></div>
    <div class="card"><div class="label">Inferencia máxima</div><div id="inferMax" class="value">-</div></div>
    <div class="card"><div class="label">Fin a fin media</div><div id="e2eAvg" class="value">-</div></div>
  </div>
  <div class="card plot-card"><canvas id="ecgCanvas"></canvas></div>
  <div class="card" style="margin-top:12px">
    <table>
      <thead><tr><th>Ventana</th><th>Clase</th><th>SR</th><th>AFIB</th><th>ST</th><th>SB</th><th>Inferencia</th><th>Fin a fin</th></tr></thead>
      <tbody id="predictions"></tbody>
    </table>
  </div>
</main>
<script>
const canvas=document.getElementById('ecgCanvas'),ctx=canvas.getContext('2d');
const leads={I:[],II:[],aVR:[]},limit=2500;
let session=new URLSearchParams(location.search).get('session')||'demo';
function resize(){const r=canvas.getBoundingClientRect();canvas.width=r.width*devicePixelRatio;canvas.height=r.height*devicePixelRatio;}
addEventListener('resize',resize);resize();
function draw(){
  ctx.fillStyle='#111827';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle='#1e293b';ctx.lineWidth=1;
  for(let i=1;i<4;i++){let y=i*canvas.height/4;ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(canvas.width,y);ctx.stroke();}
  const colors=['#22d3ee','#facc15','#a78bfa'],names=['I','II','aVR'];
  names.forEach((name,l)=>{
    const values=leads[name],top=l*canvas.height/3,bottom=(l+1)*canvas.height/3;
    ctx.strokeStyle=colors[l];ctx.lineWidth=2*devicePixelRatio;ctx.beginPath();
    values.forEach((v,i)=>{
      const x=i/Math.max(limit-1,1)*canvas.width;
      const y=top+(bottom-top)*(0.5-v*0.38);
      i?ctx.lineTo(x,y):ctx.moveTo(x,y);
    });ctx.stroke();
  });
}
async function refreshMetrics(){
  try{
    const r=await fetch('/metrics'),m=await r.json();
    const ms=v=>v==null?'—':v.toFixed(1)+' ms';
    const formatReceived=v=>{
      if(!v)return 'sin datos';
      return new Date(v).toLocaleTimeString([],{
        hour:'2-digit',minute:'2-digit',second:'2-digit',fractionalSecondDigits:3
      });
    };
    inferAvg.textContent=ms(m.inference.avg_ms);inferMin.textContent=ms(m.inference.min_ms);inferMax.textContent=ms(m.inference.max_ms);e2eAvg.textContent=ms(m.end_to_end.avg_ms);
    const latest=(m.last_received||{})[session];
    if(latest){
      window.lastReceivedAt=latest.received_at_peru||latest.received_at;
    }
    const rows=[...m.recent_predictions].sort((a,b)=>{
      const ai=Number.isInteger(a.packet_index)?a.packet_index:-1;
      const bi=Number.isInteger(b.packet_index)?b.packet_index:-1;
      return bi-ai;
    }).slice(0,12).map(r=>{
      const p=r.prediction.probabilities||{};
      return `<tr><td>${r.packet_index??'-'}</td><td><b>${r.prediction.class_name}</b></td><td>${((p.SR||0)*100).toFixed(1)}%</td><td>${((p.AFIB||0)*100).toFixed(1)}%</td><td>${((p.ST||0)*100).toFixed(1)}%</td><td>${((p.SB||0)*100).toFixed(1)}%</td><td>${ms(r.inference_ms)}</td><td>${ms(r.end_to_end_ms)}</td></tr>`;
    }).join('');
    predictions.innerHTML=rows;
  }catch(e){}
}
const proto=location.protocol==='https:'?'wss':'ws';
const ws=new WebSocket(`${proto}://${location.host}/ws/dashboard/${encodeURIComponent(session)}`);
let lastPacketTime=0;
ws.onopen=()=>{dot.classList.add('live');status.textContent='Servidor conectado — esperando nuevos puntos';};
ws.onclose=()=>{dot.classList.remove('live');status.textContent='Reconectando';setTimeout(()=>location.reload(),2000);};
ws.onmessage=e=>{
  const r=JSON.parse(e.data);
  if(r.type==='point'){
    lastPacketTime=Date.now();
    const received=r.received_at_ms
      ?formatReceived(r.received_at_ms)
      :formatReceived(Date.now());
    status.textContent=`Recibiendo señales — última muestra: ${received}`;
    ['I','II','aVR'].forEach(k=>{leads[k].push(r[k]);if(leads[k].length>limit)leads[k].shift();});
    draw();
  }
  if(r.type==='window'){
    lastPacketTime=Date.now();
    status.textContent='Ventana recibida';
    ['I','II','aVR'].forEach(k=>{leads[k]=r[k].slice(-limit);});
    draw();
  }
  if(r.type==='prediction'){
    lastPacketTime=Date.now();
    status.textContent='Predicción recibida';
    refreshMetrics();
  }
};
setInterval(()=>{
  refreshMetrics();
  if(lastPacketTime && Date.now()-lastPacketTime>8000){
    const last=window.lastReceivedAt
      ?` — última muestra: ${window.lastReceivedAt} (Perú)`
      :'';
    status.textContent=`Servidor conectado — sin nuevos paquetes desde hace más de 8 s${last}`;
  }
},1000);refreshMetrics();
</script>
</body>
</html>"""


class PredictRequest(BaseModel):
    I: list[float] = Field(..., alias="I")
    II: list[float] = Field(..., alias="II")
    aVR: list[float] = Field(..., alias="aVR")
    session_id: str | None = Field(None, alias="session_id")
    packet_index: int | None = Field(None, alias="packet_index")

    model_config = {"populate_by_name": True}


class ConnectionManager:
    def __init__(self) -> None:
        self.dashboards: dict[str, set[WebSocket]] = {}

    def register(self, session_id: str, websocket: WebSocket) -> None:
        self.dashboards.setdefault(session_id, set()).add(websocket)

    def unregister(self, session_id: str, websocket: WebSocket) -> None:
        connections = self.dashboards.get(session_id)
        if connections is not None:
            connections.discard(websocket)
            if not connections:
                self.dashboards.pop(session_id, None)

    async def broadcast(self, session_id: str, message: dict) -> None:
        stale = []
        for websocket in list(self.dashboards.get(session_id, set())):
            try:
                await websocket.send_json(message)
            except Exception:
                stale.append(websocket)
        for websocket in stale:
            self.unregister(session_id, websocket)


class ECGBuffer:
    def __init__(self) -> None:
        self._i: Deque[float] = deque(maxlen=SAMPLE_COUNT)
        self._ii: Deque[float] = deque(maxlen=SAMPLE_COUNT)
        self._avr: Deque[float] = deque(maxlen=SAMPLE_COUNT)
        self._point_count = 0
        self._points_since_prediction = 0

    def append_point(self, i: float, ii: float, avr: float) -> bool:
        self._i.append(float(i))
        self._ii.append(float(ii))
        self._avr.append(float(avr))
        self._point_count += 1
        self._points_since_prediction += 1
        if self._points_since_prediction >= SAMPLE_COUNT:
            self._points_since_prediction = 0
            return True
        return False

    def append_packet(self, i: list[float], ii: list[float], avr: list[float]) -> bool:
        if not (len(i) == len(ii) == len(avr) == SAMPLE_COUNT):
            raise ValueError(
                f"Cada derivacion debe contener exactamente {SAMPLE_COUNT} puntos."
            )
        for i_value, ii_value, avr_value in zip(i, ii, avr):
            self._i.append(float(i_value))
            self._ii.append(float(ii_value))
            self._avr.append(float(avr_value))
            self._point_count += 1
        self._points_since_prediction = 0
        return True

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(self._i, dtype=np.float32),
            np.asarray(self._ii, dtype=np.float32),
            np.asarray(self._avr, dtype=np.float32),
        )


app = FastAPI(
    title="ECG 5-second TFLite streaming server",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

runner = ECGModelRunner()
manager = ConnectionManager()
buffers: dict[str, ECGBuffer] = {}
inference_history: Deque[float] = deque(maxlen=100)
end_to_end_history: Deque[float] = deque(maxlen=100)
prediction_history: deque = deque(maxlen=100)
last_received: dict[str, dict] = {}


def received_timestamp(received_at_ms: float) -> dict:
    received_utc = datetime.fromtimestamp(
        received_at_ms / 1000,
        tz=timezone.utc,
    )
    received_peru = received_utc.astimezone(
        timezone(timedelta(hours=-5))
    )
    return {
        "received_at_ms": round(received_at_ms, 3),
        "received_at": received_utc.isoformat(timespec="milliseconds"),
        "received_at_peru": received_peru.isoformat(timespec="milliseconds"),
    }


def buffer_for(session_id: str) -> ECGBuffer:
    return buffers.setdefault(session_id, ECGBuffer())


def run_prediction(buffer: ECGBuffer) -> tuple[dict, float]:
    i, ii, avr = buffer.as_arrays()
    started = time.perf_counter_ns()
    result = runner.predict(i, ii, avr)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    return result, elapsed_ms


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": "ecg_model.tflite",
        "sample_count": SAMPLE_COUNT,
        "class_names": ["SR", "AFIB", "ST", "SB"],
    }


@app.get("/metrics")
async def metrics():
    def stats(values: Deque[float]) -> dict:
        if not values:
            return {"count": 0, "avg_ms": None, "min_ms": None, "max_ms": None}
        return {
            "count": len(values),
            "avg_ms": round(float(np.mean(values)), 3),
            "min_ms": round(float(np.min(values)), 3),
            "max_ms": round(float(np.max(values)), 3),
        }

    return {
        "inference": stats(inference_history),
        "end_to_end": stats(end_to_end_history),
        "recent_predictions": list(prediction_history),
        "last_received": dict(last_received),
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard_page():
    return HTMLResponse(
        DASHBOARD_HTML,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.post("/predict")
async def predict(request: PredictRequest):
    try:
        i = np.asarray(request.I, dtype=np.float32)
        ii = np.asarray(request.II, dtype=np.float32)
        avr = np.asarray(request.aVR, dtype=np.float32)
        started = time.perf_counter_ns()
        result = await run_in_threadpool(runner.predict, i, ii, avr)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        inference_history.append(elapsed_ms)
        response = {
            "packet_index": request.packet_index,
            "prediction": result,
            "inference_ms": round(elapsed_ms, 3),
        }
        prediction_history.append(response)

        if request.session_id:
            await manager.broadcast(
                request.session_id,
                {
                    "type": "window",
                    "packet_index": request.packet_index,
                    "I": i.tolist(),
                    "II": ii.tolist(),
                    "aVR": avr.tolist(),
                },
            )
            await manager.broadcast(
                request.session_id,
                {"type": "prediction", **response},
            )

        return response
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/binary")
async def predict_binary(
    request: Request,
):
    body = await request.body()
    header_size = 12

    if len(body) != header_size + SAMPLE_COUNT * 3 * 4:
        raise HTTPException(
            status_code=422,
            detail=(
                f"El cuerpo binario debe tener "
                f"{header_size + SAMPLE_COUNT * 3 * 4} bytes."
            ),
        )

    if body[:4] != b"ECG1":
        raise HTTPException(status_code=422, detail="Magic binario invalido.")

    sample_count = int.from_bytes(body[4:8], "little")
    if sample_count != SAMPLE_COUNT:
        raise HTTPException(
            status_code=422,
            detail=f"Se esperan {SAMPLE_COUNT} muestras por derivacion.",
        )

    i_bytes = body[header_size:header_size + SAMPLE_COUNT * 4]
    ii_bytes = body[
        header_size + SAMPLE_COUNT * 4:
        header_size + SAMPLE_COUNT * 8
    ]
    avr_bytes = body[
        header_size + SAMPLE_COUNT * 8:
        header_size + SAMPLE_COUNT * 12
    ]

    i = np.frombuffer(i_bytes, dtype="<f4").copy()
    ii = np.frombuffer(ii_bytes, dtype="<f4").copy()
    avr = np.frombuffer(avr_bytes, dtype="<f4").copy()

    started = time.perf_counter_ns()
    result = await run_in_threadpool(runner.predict, i, ii, avr)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000

    packet_index = int.from_bytes(body[8:12], "little")
    session_id = request.headers.get("x-session-id", "ecg-esp32")

    stream_interval = max(
        0,
        float(os.getenv("POINT_STREAM_INTERVAL_SECONDS", "0.002")),
    )
    for index in range(SAMPLE_COUNT):
        received_at_ms = time.time_ns() / 1_000_000
        last_received[session_id] = {
            **received_timestamp(received_at_ms),
            "packet_index": packet_index,
            "point_index": index,
        }
        await manager.broadcast(
            session_id,
            {
                "type": "point",
                "packet_index": packet_index,
                "index": index,
                "received_at_ms": round(received_at_ms, 3),
                "I": float(i[index]),
                "II": float(ii[index]),
                "aVR": float(avr[index]),
            },
        )
        if stream_interval:
            await asyncio.sleep(stream_interval)

    inference_history.append(elapsed_ms)
    response = {
        "packet_index": packet_index,
        "prediction": result,
        "inference_ms": round(elapsed_ms, 3),
    }
    prediction_history.append(response)

    await manager.broadcast(
        session_id,
        {"type": "prediction", **response},
    )

    return response


@app.websocket("/ws/dashboard/{session_id}")
async def dashboard(websocket: WebSocket, session_id: str):
    await websocket.accept()
    manager.register(session_id, websocket)
    try:
        await websocket.send_json({"type": "connected", "session_id": session_id})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.unregister(session_id, websocket)


@app.websocket("/ws/wearable/{session_id}")
async def wearable(websocket: WebSocket, session_id: str):
    await websocket.accept()
    buffer = buffer_for(session_id)
    stream_interval = max(
        0,
        float(os.getenv("POINT_STREAM_INTERVAL_SECONDS", "0.002")),
    )

    try:
        await websocket.send_json({"type": "connected", "session_id": session_id})
        while True:
            message = await websocket.receive_json()
            message_type = message.get("type")

            if message_type == "packet":
                i = message.get("I")
                ii = message.get("II")
                avr = message.get("aVR")
                if not all(isinstance(values, list) for values in (i, ii, avr)):
                    await websocket.send_json(
                        {"type": "error", "error": "I, II y aVR deben ser listas."}
                    )
                    continue

                try:
                    buffer.append_packet(i, ii, avr)
                    i_array, ii_array, avr_array = buffer.as_arrays()
                except (TypeError, ValueError) as exc:
                    await websocket.send_json(
                        {"type": "error", "error": str(exc)}
                    )
                    continue

                for index in range(SAMPLE_COUNT):
                    received_at_ms = round(time.time_ns() / 1_000_000, 3)
                    last_received[session_id] = {
                        **received_timestamp(received_at_ms),
                        "packet_index": message.get("packet_index"),
                        "point_index": index,
                    }
                    await manager.broadcast(
                        session_id,
                        {
                            "type": "point",
                            "packet_index": message.get("packet_index"),
                            "index": index,
                            "received_at_ms": received_at_ms,
                            "I": float(i_array[index]),
                            "II": float(ii_array[index]),
                            "aVR": float(avr_array[index]),
                        },
                    )
                    if stream_interval:
                        await asyncio.sleep(stream_interval)

            elif message_type == "point":
                try:
                    ready = buffer.append_point(
                        message["I"], message["II"], message["aVR"]
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    await websocket.send_json(
                        {"type": "error", "error": str(exc)}
                    )
                    continue

                received_at_ms = round(time.time_ns() / 1_000_000, 3)
                last_received[session_id] = {
                    **received_timestamp(received_at_ms),
                    "packet_index": message.get("packet_index"),
                    "point_index": message.get("index"),
                }
                await manager.broadcast(
                    session_id,
                    {
                        "type": "point",
                        "packet_index": message.get("packet_index"),
                        "index": message.get("index"),
                        "received_at_ms": received_at_ms,
                        "I": float(message["I"]),
                        "II": float(message["II"]),
                        "aVR": float(message["aVR"]),
                    },
                )

                if not ready:
                    continue

            else:
                await websocket.send_json(
                    {"type": "error", "error": "type debe ser packet o point."}
                )
                continue

            prediction, elapsed_ms = await run_in_threadpool(
                run_prediction, buffer
            )
            inference_history.append(elapsed_ms)
            received_at_ms = message.get("sent_at_ms")
            end_to_end_ms = None
            if isinstance(received_at_ms, (int, float)):
                end_to_end_ms = round(
                    (time.time_ns() / 1_000_000) - float(received_at_ms),
                    3,
                )
                end_to_end_history.append(end_to_end_ms)
            result = {
                "type": "prediction",
                "packet_index": message.get("packet_index"),
                "prediction": prediction,
                "inference_ms": round(elapsed_ms, 3),
                "end_to_end_ms": end_to_end_ms,
            }
            prediction_history.append(result)
            await websocket.send_json(result)
            await manager.broadcast(session_id, result)

    except WebSocketDisconnect:
        pass
    finally:
        buffers.pop(session_id, None)
