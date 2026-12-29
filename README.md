# ECG Server — Sunqui Detection-Latency Test

This repository provides a Dockerized ECG inference server for measuring the
detection latency of the Sunqui project. It is not a medical diagnostic
product and must not be used as a clinical decision tool.

The server:

- receives three normalized ECG leads: `I`, `II`, and `aVR`;
- accepts two different physical-device/data-source transports:
  - the **Sunqui ESP32 device** sends a compact binary window to HTTP;
  - the **laptop wearable simulator** sends JSON over WebSocket;
- maintains a rolling 2500-sample buffer for each lead;
- executes a TensorFlow Lite classifier for 5-second windows;
- sends complete ECG windows or individual points to a WebSocket dashboard;
- reports TensorFlow Lite inference time and wearable-to-server end-to-end time;
- serves a lightweight browser dashboard for visual latency testing.

The design is optimized for a single 512 MB Render instance. TensorFlow is
used only to create the model; deployment uses the small TensorFlow Lite
runtime and the standalone `ecg_model.tflite` file.

## Repository layout

```text
ECG_classification/
├── ECG_Server/
│   ├── app/
│   │   ├── main.py
│   │   ├── model_runner.py
│   │   └── __init__.py
│   ├── model/
│   │   └── ecg_model.tflite
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── render.yaml
│   ├── requirements.txt
│   ├── .dockerignore
│   └── README.md
└── ECG_Client/
    ├── wearable_simulator.py
    ├── test_signals/
    │   └── test_signals.npz
    ├── requirements.txt
    └── README.md
```

`ECG_Server` is the only deployable service. `ECG_Client` is intentionally
separate and runs directly on the laptop/PC acting as the simulated wearable.

## System architecture

### Cloud deployment

![Cloud deployment architecture for the ECG server on Render](docs/cloud-architecture.svg)

Render runs the service as a Docker container built from the repository. The
container includes the FastAPI application and the TFLite model; no external
database or persistent file storage is configured. Session buffers and metrics
are held in process memory and are cleared when the service restarts.

![Server functions diagram](docs/server_functions.svg)

The system has two independent ECG ingestion paths.

| Ingestion path | Device/source | Transport | Payload |
|---|---|---|---|
| Physical wearable | ESP32 Sunqui device | HTTPS `POST` | 30,012-byte float32 binary window |
| Laptop simulation | `ECG_Client/wearable_simulator.py` | WebSocket JSON | Complete packet or individual 500 Hz point |

Both paths produce the same normalized server representation:
`I[2500]`, `II[2500]`, and `aVR[2500]`, all as float32 arrays.

The result is classified once by `ECGModelRunner` and broadcast to:

- the device or simulated wearable;
- every dashboard WebSocket registered under the same `session_id`;
- the in-memory metrics endpoint `/metrics`.

The dashboard WebSocket channel is `/ws/dashboard/{session_id}`. The laptop
simulator uses `/ws/wearable/{session_id}`. The session name separates
independent wearable and dashboard streams.

## Data format

The CNN expects:

- five seconds per window;
- 500 Hz sample rate;
- 2500 samples per lead;
- three float32 arrays of shape `(2500,)`;
- converted to TFLite input shape `(1, 2500, 1)`;
- classes: `SR`, `AFIB`, `ST`, `SB`.

`ECG_Client/test_signals/test_signals.npz` contains test arrays:

- `I`: shape `(200, 2500)`;
- `II`: shape `(200, 2500)`;
- `aVR`: shape `(200, 2500)`;
- `y`: test label for each window.

The test NPZ is kept in `ECG_Client`, not in the server image.

## Sunqui ESP32 binary HTTP window

The physical ESP32 device does not send JSON arrays. It sends one 30,012-byte
binary window using HTTPS:

```text
POST /predict/binary
Content-Type: application/octet-stream
X-Session-ID: ecg-esp32
```

The little-endian body layout is:

| Byte range | Size | Field |
|---|---:|---|
| `0-3` | 4 bytes | ASCII magic `ECG1` |
| `4-7` | 4 bytes | `uint32` sample count: `2500` |
| `8-11` | 4 bytes | `uint32` packet index |
| `12-10011` | 10,000 bytes | 2500 little-endian float32 values of lead `I` |
| `10012-20011` | 10,000 bytes | 2500 little-endian float32 values of lead `II` |
| `20012-30011` | 10,000 bytes | 2500 little-endian float32 values of lead `aVR` |

The ESP32 does not include the arrays in a JSON string. This reduces the payload
from approximately 65 KB as text to 30,012 bytes of binary data and avoids
temporary JSON objects inside the ESP32 memory.

Example ESP32 code:

```cpp
constexpr uint32_t HEADER_SIZE = 12;
constexpr uint32_t BODY_SIZE =
    HEADER_SIZE + SAMPLE_COUNT * 3 * sizeof(float);

uint8_t *body =
    (uint8_t *)heap_caps_malloc(BODY_SIZE, MALLOC_CAP_8BIT);

body[0] = 'E';
body[1] = 'C';
body[2] = 'G';
body[3] = '1';

uint32_t sampleCount = SAMPLE_COUNT;
uint32_t packetIndex = 0;

memcpy(body + 4, &sampleCount, sizeof(sampleCount));
memcpy(body + 8, &packetIndex, sizeof(packetIndex));
memcpy(body + 12, leadI, SAMPLE_COUNT * sizeof(float));
memcpy(body + 12 + SAMPLE_COUNT * sizeof(float),
       leadII, SAMPLE_COUNT * sizeof(float));
memcpy(body + 12 + SAMPLE_COUNT * sizeof(float) * 2,
       leadAVR, SAMPLE_COUNT * sizeof(float));

WiFiClientSecure client;
client.setInsecure();

HTTPClient http;
http.setTimeout(15000);
http.begin(client,
           "ecg-classification-server.onrender.com",
           443,
           "/predict/binary",
           true);
http.addHeader("Content-Type", "application/octet-stream");
http.addHeader("X-Session-ID", "ecg-esp32");

int status = http.POST(body, BODY_SIZE);
String response = http.getString();
http.end();
heap_caps_free(body);
```

The server validates the magic value, sample count, and exact body length,
copies each float32 block into a NumPy array, executes TFLite, and broadcasts:

1. 2500 `{"type":"point","I":...,"II":...,"aVR":...}` messages to dashboard
   session `ecg-esp32`, separated by
   `POINT_STREAM_INTERVAL_SECONDS`;
2. `{"type":"prediction",...}` to the same dashboard;
3. the JSON prediction to the ESP32 HTTP response.

The ESP32 buffer contains synthetic P-QRS-T morphology or real ADC readings.
Synthetic mode may include:

- a reproducible pseudo-random noise term in I, II, and aVR;
- a slow 12-second respiratory/baseline envelope;
- per-window amplitude variation.

The server does **not** replace the 2500-point window with a copy of the whole
canvas. It transmits each index to the dashboard, at approximately 500 Hz:

```text
2500 samples per window
2 ms between server broadcasts
5 seconds per plotted window
rolling canvas limit: 2500 samples per lead
```

With each point message, the dashboard:

1. appends `I`, `II`, and `aVR`;
2. removes the oldest point after the rolling limit is reached;
3. redraws the canvas;
4. shows an ECG trace that moves continuously from right to left.

Set `POINT_STREAM_INTERVAL_SECONDS=0` for the fastest possible display
replay. The recommended value remains `0.002` to approximate a 500 Hz
acquisition cadence. This interval affects dashboard visualization only; the
ESP32 continues collecting 500 samples per second into each five-second
binary window.

## Complete-window WebSocket packet

```json
{
  "type": "packet",
  "packet_index": 0,
  "sent_at_ms": 1766510000000,
  "I": [0.1, 0.2],
  "II": [0.1, 0.2],
  "aVR": [0.1, 0.2]
}
```

The `I`, `II`, and `aVR` arrays must contain exactly 2500 values.

## Point-at-a-time WebSocket packet

```json
{
  "type": "point",
  "packet_index": 0,
  "sent_at_ms": 1766510000000,
  "index": 2499,
  "I": 0.1,
  "II": 0.2,
  "aVR": -0.1
}
```

The packet mode sends all points immediately. The point mode is useful for
simulating the 500 Hz behavior of a wearable and testing WebSocket throughput.

## Laptop wearable simulator: JSON over WebSocket

The laptop client in `ECG_Client/wearable_simulator.py` loads the NPZ test
dataset and opens a persistent WebSocket:

```text
wss://YOUR-SERVICE.onrender.com/ws/wearable/demo
```

For a complete packet:

```json
{
  "type": "packet",
  "packet_index": 0,
  "sent_at_ms": 1766510000000,
  "I": [2500 float values],
  "II": [2500 float values],
  "aVR": [2500 float values]
}
```

For 500 Hz point-at-a-time simulation:

```json
{
  "type": "point",
  "packet_index": 0,
  "sent_at_ms": 1766510000000,
  "index": 2499,
  "I": 0.1,
  "II": 0.2,
  "aVR": -0.1
}
```

Minimal Python implementation:

```python
import asyncio
import json
import time

import numpy as np
import websockets


async def simulate():
    data = np.load("test_signals/test_signals.npz")
    uri = "wss://YOUR-SERVICE.onrender.com/ws/wearable/demo"

    async with websockets.connect(uri, max_size=20_000_000) as websocket:
        print(await websocket.recv())

        i = data["I"][0].astype(float).tolist()
        ii = data["II"][0].astype(float).tolist()
        avr = data["aVR"][0].astype(float).tolist()

        await websocket.send(json.dumps({
            "type": "packet",
            "packet_index": 0,
            "sent_at_ms": time.time_ns() / 1_000_000,
            "I": i,
            "II": ii,
            "aVR": avr,
        }))

        result = json.loads(await websocket.recv())
        print(json.dumps(result, indent=2, ensure_ascii=False))


asyncio.run(simulate())
```

## Processing pipeline

### 1. WebSocket receive

The wearable endpoint accepts JSON and validates whether the message is
`packet` or `point`.

### 2. Rolling buffer

`ECGBuffer` maintains three `collections.deque` objects with
`maxlen=2500`. Adding a point when the buffer is full removes the oldest point
before adding the newest one.

In point mode, a prediction becomes ready after 2500 accepted points. The
counter resets after each detection. In packet mode, a complete five-second
window is appended and classified immediately.

The buffer is created separately for every `session_id`. It is removed when
the wearable WebSocket disconnects.

### 3. Point broadcast

Before classification, the server copies current buffer values and sends each
point to dashboards sharing the same `session_id`.

The optional `POINT_STREAM_INTERVAL_SECONDS` setting throttles the complete
packet point loop. This prevents the server from flooding WebSockets while
plotting a packet. It does not limit TensorFlow Lite.

### 4. TensorFlow Lite inference

`ECGModelRunner` performs the following work:

1. loads `ecg_model.tflite` during application startup;
2. creates and stores `input_details` and `output_details`;
3. validates one-dimensional float32 arrays;
4. reshapes each array to `(1, 2500, 1)`;
5. copies tensors into the interpreter;
6. invokes `invoke()` with one TFLite thread;
7. reads four softmax probabilities;
8. selects the class with the highest probability.

The model is compiled once and loaded once. It is not reconstructed for every
request. A mutex is used because a TFLite interpreter should not be invoked
concurrently in the same process.

### 5. Prediction response

The server sends:

```json
{
  "type": "prediction",
  "packet_index": 0,
  "prediction": {
    "class_index": 1,
    "class_name": "AFIB",
    "probabilities": {
      "SR": 0.12,
      "AFIB": 0.74,
      "ST": 0.08,
      "SB": 0.06
    }
  },
  "inference_ms": 10.0,
  "end_to_end_ms": 25.0
}
```

The result is sent to the wearable and every dashboard in the same session.

### Window counter behavior

The ESP32 uses a monotonic `uint32_t packetIndex`. It starts at zero after a
reset and is incremented after each completed HTTP transmission:

```cpp
packetIndex++;
```

It does not automatically return to zero after reaching 10. A 32-bit counter
returns to zero only after reaching `0xFFFFFFFF`, or after the ESP32 or the
selected firmware restarts.

The dashboard sorts received predictions by `packet_index` in descending
numeric order before displaying the latest 12 records. This prevents arrival
order or dictionary insertion order from making indices such as `10`, `9`,
`0`, and `1` appear inconsistent.

If a reset or redeploy occurs, the ESP32 counter and `/metrics` history can
start or restart independently:

- ESP32 reset: sets `packetIndex` back to zero;
- Render redeploy/restart: clears process-local `prediction_history`;
- cold start or instance replacement: dashboard metrics are not durable.

Metrics are in-memory only. They are useful for live testing, but they are not
a persistent database or a way to prove that the ESP32 has never restarted.

## Environment variables

### `TFLITE_THREADS`

Controls TensorFlow Lite CPU thread count.

- expected value: `1`;
- purpose: low memory and predictable CPU use;
- when to change: increase only if profiling shows that the instance has spare
  CPU and memory.

The server sets this in `ECGModelRunner`.

### `POINT_STREAM_INTERVAL_SECONDS`

Controls packet-mode delay between broadcasts of consecutive ECG points.

- expected value: `0.002`;
- at 500 Hz, a real window lasts 5 seconds;
- `0.002` seconds between 2500 points approximates the sample cadence;
- use `0` for faster simulated streaming.

This setting is used only for plotting/throttling. It is not the inference
interval. Classification begins after each complete window.

### `CORS_ORIGINS`

Controls HTTP CORS origins.

- Docker Compose default: `*`;
- Render dashboard is same-origin, so CORS is not required by the dashboard;
- for a separate frontend, set an explicit domain instead of `*`;
- multiple origins can be comma separated.

Example:

```text
CORS_ORIGINS=https://frontend.example.com
```

### `PORT`

Set automatically by Render.

The Dockerfile runs Uvicorn with:

```text
--port ${PORT:-8000}
```

Do not set `PORT` manually unless using a custom deployment platform.

## Threading and concurrency model

### Uvicorn event loop

FastAPI and Uvicorn handle WebSocket receive and JSON messages in an
asynchronous event loop. Network operations and broadcasts are designed to
yield between operations.

### Thread pool

CPU-bound work is submitted with Starlette's `run_in_threadpool`:

- `run_prediction`;
- `ECGModelRunner.predict`;
- HTTP `/predict`.

This prevents TensorFlow Lite CPU work from blocking WebSocket event handling.

### TFLite lock

`ECGModelRunner` contains a `threading.Lock`. The lock wraps tensor copy,
`invoke()`, and output retrieval. It prevents concurrent requests from
mutating the same interpreter state.

### Single Uvicorn worker

The container starts one Uvicorn worker. Multiple workers would:

- allocate multiple copies of the model;
- increase memory consumption;
- duplicate session state;
- interfere with accurate latency measurements.

### Single TFLite thread

The deployment starts with one TFLite CPU thread. This is a deliberate trade:
memory and predictability are prioritized over higher local throughput.

## Latency metrics

![ECG latency metrics diagram](docs/latency_metrics.svg)

### `inference_ms`

Measured inside `run_prediction`:

```text
invoke() + tensor output retrieval
```

This represents algorithm/model latency and is the primary Sunqui detection
latency metric.

### `end_to_end_ms`

Measured by subtracting `sent_at_ms`, sent by the wearable, from the server
response time:

```text
end_to_end_ms = server_response_ms - sent_at_ms
```

It includes network latency, WebSocket handling, buffer work, and inference.

Example: if the laptop sets `sent_at_ms` at 12:00:00.000 and Render finishes
the prediction at 12:00:02.437, `end_to_end_ms` is approximately 2437 ms.

In packet mode, `sent_at_ms` is recorded immediately before the complete 2500
point packet is sent. In point mode, it is recorded immediately before the
500 Hz stream starts. Therefore, point mode includes the time needed to collect
the complete 2500-point window, approximately five seconds, even if inference
itself takes only 10 ms.

The metric is useful for measuring the complete system, but it is not a pure
CPU or TensorFlow Lite benchmark.

| Metric | Does it include network? | Does it include 5-second buffering? | Does it include TFLite inference? |
|---|---:|---:|---:|
| `inference_ms` | No | No | Yes |
| `end_to_end_ms` | Yes | Yes | Yes |
| Average, minimum, maximum | Depends on source metric | Depends on source metric | Depends on source metric |

For the most comparable CPU algorithm measurements:

- keep inference and dashboard on the same server;
- use the same Render region;
- exclude Render cold-start time;
- repeat at least 20 to 100 windows;
- compare median and P95, not only average.

Clocks must be synchronized for accurate end-to-end measurements. A laptop and
Render server with unsynchronized system clocks can produce an inaccurate or
negative value. Windows Time and NTP synchronization are recommended.

### Metrics endpoint

`GET /metrics` returns:

- inference count;
- inference average, minimum, and maximum;
- end-to-end average, minimum, and maximum;
- the latest 100 prediction records.
- the last received point for each session.

Example:

```json
{
  "last_received": {
    "ecg-esp32": {
      "received_at_ms": 1798135837581.0,
      "received_at": "2026-12-24T18:10:37.581000+00:00",
      "received_at_peru": "2026-12-24T13:10:37.581000-05:00",
      "packet_index": 10,
      "point_index": 2499
    }
  }
}
```

`received_at_ms` is epoch time measured by the server when it broadcasts the
last point. `received_at` is the equivalent ISO 8601 date and time in UTC.
`received_at_peru` is the equivalent ISO 8601 date and time in Peru, using
UTC-5 year-round. These values identify the final sample seen by the server.
They are process-local and reset after a Render redeploy or restart.

The frontend refreshes the metrics endpoint once per second.

## Browser dashboard

Open:

```text
http://localhost:8000/?session=demo
https://YOUR-SERVICE.onrender.com/?session=demo
```

The dashboard:

- opens `/ws/dashboard/{session}`;
- draws `I`, `II`, and `aVR`;
- maintains 2500 points per lead;
- shows detected class and probabilities;
- displays average/minimum/maximum inference time;
- displays average end-to-end time;
- shows recent prediction records.

Example dashboard view with sample ECG signals:

![Example ECG dashboard showing sample signals and prediction metrics](docs/dashboard-preview.png)

This is an illustrative screenshot. The displayed predictions and latency
measurements vary with the input arrays, server load, and deployment environment.

When a binary window arrives, the server transmits 2500 individual dashboard
messages rather than replacing the canvas with one complete window. This makes
the trace scroll continuously point by point:

```json
{
  "type": "point",
  "packet_index": 0,
  "index": 2499,
  "I": 0.42,
  "II": 0.31,
  "aVR": -0.20
}
```

The dashboard is intentionally dependency-free JavaScript and CSS. It does not
need a separate frontend build or Node.js deployment.

When using the Sunqui ESP32, open the dashboard with the session header value:

```text
https://YOUR-SERVICE.onrender.com/?session=ecg-esp32
```

When using the laptop simulator, use the same session passed to the process:

```text
https://YOUR-SERVICE.onrender.com/?session=demo
python wearable_simulator.py --server wss://YOUR-SERVICE.onrender.com --session demo --mode packet
```

## HTTP endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | ECG and latency dashboard |
| `/health` | GET | Container health check |
| `/metrics` | GET | Latency and prediction JSON |
| `/predict` | POST | Direct JSON TFLite inference |
| `/predict/binary` | POST | Sunqui ESP32 30,012-byte float32 window |
| `/docs` | GET | Swagger/OpenAPI UI |
| `/ws/wearable/{session}` | WS | Wearable input |
| `/ws/dashboard/{session}` | WS | Frontend output |

## Exact endpoint call sequence

![Endpoint call sequence diagram](docs/endpoint_call_sequence.svg)

The system uses HTTP and WebSockets for different jobs:

- the physical Sunqui ESP32 sends binary data through `POST /predict/binary`;
- the laptop wearable simulator sends JSON through `/ws/wearable/{session}`;
- the browser receives points and predictions through
  `/ws/dashboard/{session}`;
- `/predict` is an additional direct HTTP JSON endpoint for API testing.

### 1. Deployment starts the server

Before a user opens the dashboard, Uvicorn starts `app.main:app`.
FastAPI creates `ECGModelRunner`, which loads `model/ecg_model.tflite` once.
No ECG data has arrived at this point.

Render also configures and can periodically call `/health`.

`GET /health` is a lightweight liveness check:

- Render or a monitoring system calls it;
- it does not execute TFLite;
- it does not send ECG points;
- it returns model name, sample count, and class names.

### 2. A browser opens the dashboard

When the user opens:

```text
https://YOUR-SERVICE.onrender.com/?session=demo
```

the browser calls:

```text
GET /
```

FastAPI executes `dashboard_page()` and returns `DASHBOARD_HTML`, containing
HTML, CSS, canvas JavaScript, metric JavaScript, and WebSocket code.

No classification is started by loading `/`.

### 3. The dashboard opens its session WebSocket

The JavaScript in `DASHBOARD_HTML` reads `session=demo` and opens:

```text
wss://YOUR-SERVICE.onrender.com/ws/dashboard/demo
```

The server executes `dashboard(websocket, session_id)`, accepts the connection,
and registers that WebSocket in `ConnectionManager` under `demo`.

This channel is output-only for the current application:

- the server sends `point` messages;
- the server sends `prediction` messages;
- the browser listens and redraws the canvas.

The dashboard does not send ECG arrays on this channel.

### 4. The browser requests metrics

Immediately after opening the page, JavaScript calls:

```text
GET /metrics
```

It then repeats that request every second using `setInterval(refreshMetrics,
1000)`.

`GET /metrics` returns in-memory values from:

- `inference_history`;
- `end_to_end_history`;
- `prediction_history`.

This HTTP endpoint is called by the browser, not by the wearable. A browser
refresh or dashboard metric request does not create inference.

The histories are process-local and reset if Render restarts or redeploys.

### 5. The wearable opens its WebSocket

`wearable_simulator.py` calls `connect(args)` and opens:

```text
wss://YOUR-SERVICE.onrender.com/ws/wearable/demo
```

The server executes `wearable(websocket, session_id)` and creates or retrieves
the `ECGBuffer` for `demo`.

The WebSocket stays open while the simulator sends packets or points. It is not
a new HTTP request for every sample.

### 6. The wearable sends a complete packet

In packet mode, `wearable_simulator.py` creates `sent_at_ms` and sends one JSON
message containing three arrays of 2500 values:

```text
JSON message over /ws/wearable/demo
```

The server:

1. validates the three arrays;
2. calls `ECGBuffer.append_packet(...)`;
3. copies the rolling buffer to NumPy arrays;
4. sends each 2500-point index to `/ws/dashboard/demo`;
5. waits `POINT_STREAM_INTERVAL_SECONDS` between point broadcasts;
6. invokes `run_prediction(...)`;
7. adds `inference_ms` and `end_to_end_ms` to metric histories;
8. sends `prediction` JSON to the wearable and dashboard.

No HTTP `/predict` call happens in this flow.

### 7. The wearable sends individual points

In point mode, `wearable_simulator.py` sends 2500 separate JSON messages:

```text
type = "point"
I / II / aVR
packet_index
index
sent_at_ms
```

Each message arrives through `/ws/wearable/{session_id}`. The server adds it to
the session buffer and broadcasts it to the dashboard.

Classification occurs only after the buffer has accepted 2500 points since the
counter reset. It does not execute TFLite for every individual point.

### 8. TensorFlow Lite executes

At the complete-window boundary, the server calls:

```text
run_prediction(buffer)
  -> runner.predict(i, ii, avr)
  -> interpreter.invoke()
```

The invocation is measured by `inference_ms`.

The prediction is then sent:

- through the wearable WebSocket as a response;
- through the dashboard WebSocket using `ConnectionManager.broadcast`;
- into the in-memory metric lists used by `/metrics`.

### 9. When `/predict` is called

`POST /predict` is a direct JSON API for testing or external API clients.

Example:

```powershell
Invoke-RestMethod `
  -Uri "https://YOUR-SERVICE.onrender.com/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body $json
```

This endpoint does not open a WebSocket or broadcast to dashboards. It executes
TFLite and returns one JSON prediction.

### 10. When `/predict/binary` is called

The Sunqui ESP32 sends `application/octet-stream` to `/predict/binary`. The
server does not treat this body as JSON.

The call sequence is:

```text
ESP32
  |
  | POST /predict/binary
  | X-Session-ID: ecg-esp32
  | Content-Type: application/octet-stream
  v
FastAPI binary validation
  |
  +-- validate ECG1 magic
  +-- validate 2500 samples
  +-- validate exact 30012-byte body
  |
  v
NumPy float32 arrays: I, II, aVR
  |
  v
ECGModelRunner.predict()
  |
  v
Prediction JSON
  |
  +-- HTTP response to the ESP32
  +-- 2500 WebSocket point broadcasts to /ws/dashboard/ecg-esp32
  +-- WebSocket prediction broadcast to /ws/dashboard/ecg-esp32
  +-- in-memory metrics history
```

### Endpoint summary table

| Endpoint | Initiator | Frequency | Purpose |
|---|---|---|---|
| `GET /` | Browser | Once per page load | Return dashboard HTML |
| `GET /health` | Render or monitor | Periodic health polling | Verify server process |
| `GET /metrics` | Dashboard JavaScript | Once per second | Read metric histories |
| `POST /predict` | HTTP API client | Per direct test request | Direct TFLite inference |
| `POST /predict/binary` | Sunqui ESP32 | One window per 5 seconds | Binary TFLite inference and dashboard broadcast |
| `GET /docs` | Browser/user | On demand | Swagger documentation |
| `WS /ws/wearable/{session}` | Wearable simulator | One persistent connection | Send ECG data |
| `WS /ws/dashboard/{session}` | Browser dashboard | One persistent connection | Receive points/predictions |

Direct HTTP prediction body:

```json
{
  "I": [2500 numbers],
  "II": [2500 numbers],
  "aVR": [2500 numbers]
}
```

## Local Docker deployment

From `ECG_Server`:

```powershell
docker compose up --build
```

Open:

```text
http://localhost:8000/
http://localhost:8000/docs
http://localhost:8000/health
http://localhost:8000/metrics
```

Stop and remove containers:

```powershell
docker compose down
```

Build only:

```powershell
docker build -t ecg-server .
docker run --rm -p 8000:8000 --env TFLITE_THREADS=1 ecg-server
```

## Render deployment with Docker

Create a Render Web Service:

| Field | Value |
|---|---|
| Repository | GitHub repository |
| Language/Runtime | Docker |
| Branch | `main` |
| Root Directory | `ECG_Server` |
| Dockerfile Path | `Dockerfile` |
| Instance | Free |
| Health Check Path | `/health` |

Render environment variables:

| Key | Value |
|---|---|
| `TFLITE_THREADS` | `1` |
| `POINT_STREAM_INTERVAL_SECONDS` | `0.002` |

Do not configure a Build Command or Start Command manually. Render provides
`PORT`, and the Dockerfile starts Uvicorn with that port.

Expected public URLs:

```text
Dashboard:
https://YOUR-SERVICE.onrender.com/?session=ecg-esp32

Health:
https://YOUR-SERVICE.onrender.com/health

Wearable WebSocket:
wss://YOUR-SERVICE.onrender.com/ws/wearable/demo

Dashboard WebSocket:
wss://YOUR-SERVICE.onrender.com/ws/dashboard/ecg-esp32

Sunqui binary input:
POST https://YOUR-SERVICE.onrender.com/predict/binary
```

The free instance can sleep when idle. The first request after sleep includes
container startup time and must not be counted as algorithm detection latency.
Warm the instance before collecting results.

## Running the wearable client

The laptop client is in `ECG_Client`. Docker is not required.

```powershell
cd "C:\Users\juanz\Desktop\Universidad\ECG_classification\ECG_Client"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python wearable_simulator.py --server wss://YOUR-SERVICE.onrender.com --session demo --repeat 20
```

Complete packet mode:

```powershell
python wearable_simulator.py --server wss://YOUR-SERVICE.onrender.com --session demo --mode packet --repeat 20 --interval 5
```

Point-at-500-Hz mode:

```powershell
python wearable_simulator.py --server wss://YOUR-SERVICE.onrender.com --session demo --mode point --repeat 20 --sample-rate 500
```

For local server testing:

```powershell
python wearable_simulator.py --server ws://localhost:8000 --session demo --repeat 20
```

## Upload to GitHub

If GitHub CLI is installed:

```powershell
cd "C:\Users\juanz\Desktop\Universidad\ECG_classification"
gh auth login
gh repo create ECG_classification --public --source=. --remote=origin --push
```

If you create an empty repository manually on GitHub:

```powershell
cd "C:\Users\juanz\Desktop\Universidad\ECG_classification"
git init
git add .
git commit -m "Add Dockerized ECG latency test server and local wearable client"
git branch -M main
git remote add origin https://github.com/YOUR_USER/YOUR_REPOSITORY.git
git push -u origin main
```

If Git was already initialized:

```powershell
git add ECG_Server ECG_Client
git commit -m "Add Dockerized ECG latency test server and local wearable client"
git branch -M main
git push -u origin main
```

## Troubleshooting

- Docker daemon unavailable: start Docker Desktop.
- Server port occupied: use `-p 8080:8000`.
- `TFLite model not found`: verify `ECG_Server/model/ecg_model.tflite`.
- No prediction in point mode: 2500 new points are required.
- Dashboard has no points: verify that both WebSocket sessions match.
- ESP32 has no dashboard points: verify `X-Session-ID: ecg-esp32` and open
  `/?session=ecg-esp32`;
- Binary window rejected: verify 30,012 bytes, little-endian float32 values,
  magic `ECG1`, sample count `2500`, and exact block sizes;
- Render cold start: first request is startup latency, not detection latency.
- Negative end-to-end latency: synchronize laptop/server clocks with NTP.
- WebSocket disconnect behind Render: verify `wss://`, not `ws://`.

## Included files

- `app/main.py`: FastAPI routes, WebSockets, rolling buffers, dashboard,
  metrics, and broadcast manager.
- `app/model_runner.py`: TFLite loading, input validation, locking, prediction,
  and class/probability mapping.
- `model/ecg_model.tflite`: deployment model.
- `Dockerfile`: server container.
- `docker-compose.yml`: optional local server container.
- `render.yaml`: Render Docker deployment configuration.
