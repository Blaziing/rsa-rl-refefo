# RSA-RL REFEFO

Plataforma de simulación RSA (*Routing and Spectrum Assignment*) sobre la red óptica argentina REFEFO con Flex-Grid, entrenada mediante *Reinforcement Learning* (PPO) utilizando Stable-Baselines3.

El simulador permite evaluar y comparar algoritmos de enrutamiento y asignación espectral sobre la topología real de la Red Federal de Fibra Óptica (REFEFO), con **304 slots de 12.5 GHz** por enlace (C-band completa).

---

## 🚀 Puesta en Funcionamiento Rápida

### En Linux (Recomendado/Automatizado)
Copia y pega los siguientes comandos en tu terminal. El script configurará el entorno e instalará las dependencias de forma automática:

```bash
# 1. Clonar el repositorio
git clone https://github.com/Blaziing/rsa-rl-refefo.git
cd rsa-rl-refefo

# 2. Ejecutar el lanzador automático
./run.sh
```

### En Windows u Otros (Manual)
Si prefieres configurar el entorno virtual de forma manual o estás en Windows:

```bash
# 1. Clonar el repositorio
git clone https://github.com/Blaziing/rsa-rl-refefo.git
cd rsa-rl-refefo

# 2. Crear e iniciar entorno virtual
python3 -m venv venv
source venv/bin/activate  # En Windows usa: venv\Scripts\activate

# 3. Instalar dependencias y ejecutar
pip install -r requirements.txt
python run_demo.py
```

---

## 🕹️ Características de la Interfaz Interactiva (`run_demo.py`)

Al ejecutar el demostrador, se presenta una interfaz interactiva de consola que guía al usuario en las siguientes tareas:

1. **Selección de Modo:**
   * **Modo Nacional (Punto a Punto):** Selecciona cualquier par de nodos origen/destino de Argentina para analizar rutas (K-Paths) y espectro.
   * **Modo Regional:** Entrena o evalúa el modelo restringiendo las asignaciones de espectro y recursos exclusivamente a una región geográfica específica (por ejemplo, *Buenos Aires*, *Córdoba*, etc.).
2. **Visualización y Filtrado:**
   * Análisis de los 5 caminos más cortos (K-Paths) ordenados por longitud y estimación física de GSNR mediante GNPy.
   * Filtrado de caminos por cantidad máxima de saltos (*Hops*).
   * Inspección visual en consola del espectro Flex-Grid (slots libres vs. ocupados).
3. **Entrenamiento y Guardado:**
   * Posibilidad de entrenar un agente PPO desde cero configurando los pesos de recompensa (*Acceptance*, *GSNR*, *OSNR*, *Distance*, *Occupancy*, *Fragmentation*).
   * Al finalizar o interrumpir el entrenamiento, el script te preguntará si deseas guardar el modelo resultante con un nombre personalizado en la carpeta de la región correspondiente.
4. **Evaluación Detallada:**
   * Evalúa el agente cargado a lo largo de un número configurable de episodios (5, 10, 20 o 50).
   * **Filtro Regional Activo:** En modo regional, la tabla final de asignación de slots se filtra de forma inteligente para mostrar únicamente las demandas locales a la región y sus nodos vecinos, omitiendo el tráfico ajeno.
5. **Comparativa Multi-Algoritmo:**
   * Compara los resultados métrica por métrica de tres enfoques:
     1. **First-Fit (Baseline):** Asignación convencional secuencial de primer bloque libre.
     2. **Pulp (Óptimo matemático):** Resultados de programación lineal entera.
     3. **PPO (Reinforcement Learning):** El modelo entrenado inteligente.

---

## 🧪 Ejecución de Tests

El proyecto cuenta con una cobertura completa de pruebas unitarias para garantizar el correcto funcionamiento del entorno, el gestor espectral y la topología:

```bash
pytest tests/ -v
```

---

## 📋 Estructura del Repositorio

```
rsa-rl-refefo/
├── data/
│   ├── network_mashe.json                    # Topología de red (174 nodos, 206 enlaces)
│   ├── Demanda_Base.csv                      # Tráfico base de demandas
│   ├── Demandas_REFEFO.csv                   # Base de demandas completa con K-paths y GSNR
│   └── equipament_real_marcos_corregido.json # Parámetros de equipos físicos
│
├── src/
│   ├── config.py          # Configuración del entorno, arquitectura y pesos de recompensa
│   ├── topology.py        # Carga del grafo de red y cálculo de K-paths más cortos
│   ├── demands.py         # Modelado y lectura de las demandas de tráfico
│   ├── spectrum.py        # Gestor de slots Flex-Grid y cálculo de fragmentación
│   ├── rsa.py             # Lógica de asignación RSA (Routing and Spectrum Assignment)
│   ├── gnpy_interface.py  # Cache de estimación física GNPy
│   ├── metrics.py         # Recolector de métricas de simulación (tasa de bloqueo, throughput, etc.)
│   ├── env.py             # Entorno de Gymnasium compatible con Stable-Baselines3
│   └── train.py           # Funciones de carga, guardado y entrenamiento de PPO
│
├── tests/                 # Suite de tests unitarios del proyecto
├── results/               # Modelos guardados y evaluados
│   └── models/
│       └── 1MV8.zip                          # Modelo global pre-entrenado
│
├── requirements.txt       # Librerías de Python requeridas (stable-baselines3, rich, questionary, networkx, etc.)
├── .gitignore             # Configuración de archivos excluidos en Git
├── run.sh                 # Lanzador automático de entorno virtual y simulación para Linux
└── README.md              # Documentación del proyecto (este archivo)
```

---

## ⚙️ Especificaciones de Transmisión Óptica

* **Banda de Operación:** Banda C completa (191.3 THz a 196.1 THz), dividida en 304 slots de 12.5 GHz cada uno.
* **Modelo Flex-Grid (ITU-T G.694.1):** Adaptación dinámica de ancho de banda según bitrate y modulación:

| Bitrate (Gbps) | Modulación | Slots requeridos | Ancho de banda (GHz) |
|---|---|---|---|
| 100 | DP-QPSK | 4 | 50.0 |
| 200 | DP-16QAM | 4 | 50.0 |
| 300 | DP-8QAM | 8 | 100.0 |
| 400 | DP-16QAM | 8 | 100.0 |

---

## 🏆 Función de Recompensa del Agente

La recompensa de RL se optimiza combinando múltiples objetivos ponderados:

$$Reward = w_{acc} \cdot R_{acceptance} + w_{gsnr} \cdot R_{gsnr} + w_{osnr} \cdot R_{osnr} + w_{dist} \cdot R_{distance} + w_{occ} \cdot R_{occupancy} - w_{frag} \cdot R_{fragmentation}$$

Todos los pesos son modificables en [src/config.py](file:///home/tomi/Documents/rsa-rl-refefo/src/config.py).
