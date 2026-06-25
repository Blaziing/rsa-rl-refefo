# RSA-RL REFEFO

Plataforma de simulación RSA (*Routing and Spectrum Assignment*) sobre la red óptica argentina REFEFO con Flex-Grid, entrenada mediante *Reinforcement Learning* (PPO).

---

## 🚀 Puesta en Funcionamiento Rápida

Copia y pega los siguientes comandos directamente en tu terminal para descargar, configurar y ejecutar el proyecto:

```bash
# 1. Clonar el repositorio
git clone https://github.com/blaziing/rsa-rl-refefo.git
cd rsa-rl-refefo

# 2. Crear entorno virtual
python3 -m venv venv
source venv/bin/activate

# 3. Instalar las dependencias
pip install -r requirements.txt

# 4. Ejecutar la interfaz interactiva (demostrador)
python run_demo.py
```

*Nota: Si estás usando Windows, reemplaza `source venv/bin/activate` por `venv\Scripts\activate`.*

---

## 🧪 Ejecución de Tests

Para verificar que todos los componentes y algoritmos del simulador funcionan correctamente, corre el siguiente comando en el entorno virtual activo:

```bash
pytest tests/ -v
```

---

## 📋 Estructura del Proyecto

```
rsa-rl-refefo/
├── data/
│   ├── network_mashe.json                    # Topología GNPy (174 nodos, 206 enlaces)
│   ├── Demanda_Base.csv                      # Tráfico base (512 demandas)
│   ├── Demandas_REFEFO.csv                   # Demandas con k-paths y GSNR (4996 filas)
│   └── equipament_real_marcos_corregido.json # Parámetros de equipos ópticos
│
├── src/
│   ├── config.py          # Configuración centralizada
│   ├── topology.py        # Construcción del grafo NetworkX
│   ├── demands.py         # Carga y modelado de demandas
│   ├── spectrum.py        # Modelo Flex-Grid (304 slots/enlace)
│   ├── rsa.py             # Operaciones RSA
│   ├── gnpy_interface.py  # Interfaz con GNPy
│   ├── metrics.py         # Métricas de evaluación
│   ├── env.py             # Entorno Gymnasium REFEFOEnv
│   └── train.py           # Entrenamiento PPO (SB3)
│
├── tests/                 # Tests unitarios por módulo
├── results/               # Modelos entrenados
│   └── models/
│       ├── 1MV8.zip                          # Modelo entrenado 1MV8
│       └── Buenos Aires/
│           └── algo3.zip                     # Modelo regional Buenos Aires (activo)
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Arquitectura del Modelo Espectral

- **Slots**: 304 por enlace (12.5 GHz cada uno)
- **Banda**: 191.3 THz → 196.1 THz (C-band completa)
- **Granularidad**: Flex-Grid ITU-T G.694.1

| Bitrate | Modulación | Slots |
|---------|-----------|-------|
| 100 Gbps | DP-QPSK | 4 |
| 200 Gbps | DP-16QAM | 4 |
| 300 Gbps | DP-8QAM | 8 |
| 400 Gbps | DP-16QAM | 8 |

---

## 🧠 Espacio de Acciones y Observaciones

- **Observación**: vector de 28 dimensiones (demanda + 5 paths × 5 características)
- **Acción**: discreta de 15 valores (5 paths × 3 bloques candidatos por path)

---

## 🏆 Función de Recompensa

```
reward = w_acceptance × r_aceptación
       + w_gsnr       × r_gsnr
       + w_osnr       × r_osnr
       + w_distance   × r_distancia
       + w_occupancy  × r_ocupación
       - w_fragment   × r_fragmentación
```

Los pesos son configurables en `src/config.py`.
