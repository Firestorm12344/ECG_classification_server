# ECG Server — prueba de latencia del algoritmo Sunqui

Servidor independiente de procesamiento ECG diseñado para probar la latencia
de detección del proyecto Sunqui.

El servicio recibe señales normalizadas de tres derivaciones, mantiene un buffer
de los últimos 2500 puntos de cada derivación y ejecuta una red TensorFlow
Lite para clasificar cada segmento de cinco segundos a 500 Hz. También entrega
puntos y predicciones a un dashboard mediante WebSockets.

Esta implementación no representa una clasificación clínica ni reemplaza a un
profesional médico. Se utiliza para medir el rendimiento del algoritmo de
detección y validar el flujo wearable -> servidor -> frontend.

## Contenido

```text
ECG_classification/
├── ECG_Server/                 <- Desplegable en Render mediante Docker
│   ├── app/
│   │   ├── main.py             <- API HTTP, WebSockets, buffer y dashboard
│   │   └── model_runner.py     <- Interfaz segura con el Interpreter TFLite
│   ├── model/
│   │   └── ecg_model.tflite
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── render.yaml
│   ├── requirements.txt
│   └── .dockerignore
└── ECG_Client/                 <- Simulador ejecutado en la computadora wearable
    ├── wearable_simulator.py
    ├── test_signals/
    │   └── test_signals.npz
    ├── Dockerfile
    └── requirements.txt
```

Las carpetas están separadas deliberadamente: el servicio desplegado no incluye
el simulador ni los datos de prueba.

## Arquitectura global

```text
Wearable o ECG_Client
        |
        | WebSocket: paquete de 2500 puntos o 2500 mensajes punto a punto
        v
ECG_Server
        |
        ├── ECGBuffer por session_id
        │     ├── deque I: 2500 muestras
        │     ├── deque II: 2500 muestras
        │     └── deque aVR: 2500 muestras
        |
        ├── ECGModelRunner
        │     └── TensorFlow Lite Interpreter
        |
        └── ConnectionManager
              |
              | WebSocket
              v
         Dashboard/frontend
```

Hay dos canales WebSocket independientes:

- `/ws/wearable/{session_id}` recibe datos.
- `/ws/dashboard/{session_id}` recibe puntos y predicciones para graficar.

El `session_id` permite que varios usuarios o wearables trabajen simultáneamente
sin mezclar sus buffers.

## Flujo de datos

### 1. Muestreo

El modelo utiliza señales normalizadas con:

- duración: 5 segundos;
- frecuencia: 500 Hz;
- puntos por derivación: `500 * 5 = 2500`;
- derivaciones: `I`, `II` y `aVR`;
- clases: `SR`, `AFIB`, `ST`, `SB`.

`ECG_Client/test_signals/test_signals.npz` contiene 200 ventanas extraídas de
los datos de prueba. Las claves son:

- `I`: matriz `(200, 2500)`;
- `II`: matriz `(200, 2500)`;
- `aVR`: matriz `(200, 2500)`;
- `y`: etiqueta real de cada ventana.

### 2. Recepción

El cliente puede enviar un paquete completo:

```json
{
  "type": "packet",
  "packet_index": 0,
  "sent_at_ms": 1766510000000,
  "I": [0.1, 0.2, "...2500 valores"],
  "II": [0.1, 0.2, "...2500 valores"],
  "aVR": [0.1, 0.2, "...2500 valores"]
}
```

También puede enviar cada punto:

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

En modo punto, el buffer activa la detección al completar 2500 muestras.

### 3. Buffer

`ECGBuffer` usa tres `deque(maxlen=2500)`. Al recibir un punto nuevo:

1. elimina automáticamente el punto más antiguo si el buffer está lleno;
2. agrega el punto nuevo;
3. incrementa el contador de puntos desde la última detección;
4. activa el intérprete al alcanzar nuevamente 2500 puntos.

El buffer es por sesión. Cuando el WebSocket del wearable se desconecta,
su buffer se elimina para no conservar memoria innecesaria.

### 4. Inferencia

`ECGModelRunner` carga `ecg_model.tflite` una sola vez al iniciar el servidor.
Cada inferencia:

1. convierte las tres señales a float32;
2. valida forma `(2500,)`;
3. realiza reshape `(1, 2500, 1)`;
4. copia cada derivación a un tensor TFLite;
5. llama `invoke()`;
6. obtiene las cuatro probabilidades;
7. selecciona la clase de mayor probabilidad.

TFLite utiliza `num_threads=1` por defecto para mantener la memoria baja y
el comportamiento estable en Render. En hardware local, esta configuración
puede ajustarse con `TFLITE_THREADS`.

### 5. Respuesta y visualización

El mensaje de predicción contiene:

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

El frontend usa el dashboard WebSocket para:

- dibujar las tres derivaciones;
- mostrar el nombre de la clase detectada;
- mostrar probabilidades;
- graficar/mostrar inferencia, mínimo, máximo y promedio;
- medir fin a fin desde `sent_at_ms` hasta la respuesta.

## Diseño de concurrencia y hilos

### Event loop

FastAPI y Uvicorn ejecutan la recepción WebSocket y los broadcasts dentro del
event loop asincrónico. El loop no debe bloquearse con operaciones de NumPy o
TFLite.

### Thread pool

Las llamadas:

- `run_prediction(...)`;
- `runner.predict(...)`;
- la inferencia HTTP de `/predict`.

se ejecutan mediante `run_in_threadpool`. Así, operaciones CPU-bound no bloquean
el envío de eventos WebSocket.

### Lock del intérprete

`ECGModelRunner` contiene un `threading.Lock`. El Interpreter TFLite puede ser
invocado desde varios requests concurrentes, pero el mismo intérprete no debe
ejecutarse simultáneamente. El lock serializa `set_tensor`, `invoke()` y
`get_tensor`.

### Un solo hilo TFLite

El Dockerfile define `TFLITE_THREADS=1`. Esto reduce consumo de memoria y evita
contención entre threads en el plan gratuito de 512 MB.

### Un solo proceso Uvicorn

El servidor inicia `--workers 1`. Multiples procesos duplicarían el modelo,
la memoria y los buffers. Una instancia mantiene aproximadamente el mismo
modelo TFLite cargado una sola vez.

## Clases principales

### `ECGModelRunner`

Ubicación: `app/model_runner.py`.

- carga el modelo desde `model/ecg_model.tflite`;
- obtiene los detalles de entrada y salida;
- valida las tres derivaciones;
- bloquea el intérprete durante la inferencia;
- normaliza probabilidades;
- devuelve clase, índice y probabilidades.

### `ECGBuffer`

Ubicación: `app/main.py`.

- administra los últimos 2500 puntos por derivación;
- activa cada detección en el modo punto;
- conserva de forma independiente el estado de cada `session_id`.

### `ConnectionManager`

- registra dashboards por sesión;
- elimina conexiones caídas;
- transmite puntos y predicciones a todos los dashboards de una sesión.

### FastAPI app

Expone:

- `GET /`: dashboard.
- `GET /health`: estado del servidor.
- `GET /metrics`: estadísticas JSON.
- `POST /predict`: inferencia HTTP.
- `WS /ws/wearable/{session_id}`: entrada de datos.
- `WS /ws/dashboard/{session_id}`: salida hacia frontend.

## Mediciones de latencia

El proyecto Sunqui puede medir:

- `inference_ms`: tiempo que consume TFLite desde `invoke()` hasta obtener la
  salida. Esta es la latencia principal del algoritmo de detección.
- `end_to_end_ms`: tiempo desde `sent_at_ms` del wearable hasta que el servidor
  completa la predicción. Incluye la red, el buffer y la inferencia.
- tiempo de graficación: medido visualmente o desde el frontend como apoyo.

`GET /metrics` devuelve promedio, mínimo, máximo y últimas predicciones.
Mantiene una cola de hasta 100 mediciones.

La medición `end_to_end_ms` necesita relojes sincronizados si el cliente y el
servidor están en equipos distintos. Para medir latencia de red local es mejor
usar Docker o ejecutar ambos equipos en la misma red. En producción, la
sincronización NTP reduce sesgos, aunque no garantiza una medición perfecta.

## Ejecutar con Docker en Windows

Desde la carpeta raíz del repositorio:

```powershell
cd ECG_Server
docker compose up --build
```

Abra:

- dashboard: `http://localhost:8000`;
- prueba: `http://localhost:8000/?session=docker-demo`;
- Swagger: `http://localhost:8000/docs`;
- salud: `http://localhost:8000/health`;
- métricas: `http://localhost:8000/metrics`.

Docker Compose inicia el servidor y luego el cliente automáticamente.
El simulador enviará 20 ventanas desde `ECG_Client/test_signals`.

Para detener y eliminar contenedores:

```powershell
docker compose down
```

Para ejecutar solo el servidor:

```powershell
cd ECG_Server
docker compose up --build ecg-server
```

## Ejecutar el cliente por separado

Localmente:

```powershell
cd ECG_Client
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python wearable_simulator.py --server ws://localhost:8000 --session demo --repeat 20
```

En modo ventanas completas:

```powershell
python wearable_simulator.py --server ws://localhost:8000 --session demo --mode packet --repeat 20 --interval 5
```

En modo punto a punto a 500 Hz:

```powershell
python wearable_simulator.py --server ws://localhost:8000 --session demo --mode point --repeat 20 --sample-rate 500
```

Como contenedor Docker independiente:

```powershell
cd ECG_Client
docker build -t ecg-client .
docker run --rm ecg-client
```

Para un servidor que no esté en la misma red Docker, cambie el argumento:

```powershell
docker run --rm ecg-client python wearable_simulator.py --server wss://SU-SERVICIO.onrender.com --session demo --repeat 20
```

## Deploy directo en Render con Docker

1. Suba el repositorio a GitHub.
2. En Render seleccione **New > Blueprint**.
3. Seleccione el repositorio.
4. Render encontrará `ECG_Server/render.yaml`.
5. Cree el servicio web.

Si usa Render manualmente:

- runtime: Docker;
- root directory: `ECG_Server`;
- Dockerfile: `Dockerfile`;
- health check: `/health`;
- variables:
  - `TFLITE_THREADS=1`;
  - `POINT_STREAM_INTERVAL_SECONDS=0.002`.

Render agregará automáticamente `PORT`; el Dockerfile lo usa.
El plan gratuito puede dormir el servicio por inactividad. La primera conexión
puede incluir latencia de arranque y no debe contabilizarse como tiempo del
algoritmo.

La URL WebSocket será `wss://SU-SERVICIO.onrender.com`.

## Subir el proyecto a GitHub

Ejecute desde la carpeta raíz `ECG_classification` en PowerShell.

### Repositorio nuevo desde GitHub CLI

Si tiene GitHub CLI y ya inició sesión:

```powershell
gh auth login
gh repo create ECG_classification --public --source=. --remote=origin --push
```

### Repositorio creado manualmente en GitHub

Primero cree un repositorio vacío en GitHub, sin README ni .gitignore.
Luego copie y pegue:

```powershell
git init
git add .
git commit -m "Add Dockerized ECG latency test server and wearable client"
git branch -M main
git remote add origin https://github.com/SU_USUARIO/SU_REPOSITORIO.git
git push -u origin main
```

Si ya inicializó Git:

```powershell
git add ECG_Server ECG_Client
git commit -m "Add Dockerized ECG latency test server and wearable client"
git branch -M main
git push -u origin main
```

## Solución de problemas

- `Cannot connect to Docker daemon`: abra Docker Desktop.
- `Address already in use`: cambie `8000:8000` a `8080:8000`.
- `Session cannot display prediction`: abra dashboard con el mismo `session_id`.
- `Modo point no recibe predicción`: son necesarias 2500 muestras nuevas.
- `TFLite no carga`: confirme `ECG_Server/model/ecg_model.tflite`.
- `Pruebas lentas en Render`: espere el primer arranque y excluya la cola de sueño.
- `Fin a fin negativo`: sincronice la hora de la laptop con Windows o NTP.

## Dependencias principales

Servidor:

- FastAPI;
- Uvicorn;
- NumPy;
- TensorFlow Lite Runtime;
- WebSockets.

Docker:

- Python 3.11 slim;
- proceso único Uvicorn;
- un intérprete TFLite;
- un hilo TFLite.
