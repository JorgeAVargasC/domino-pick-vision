# domino-pick-vision

Versión mínima de la visión del dominó: llega un número `N` (0–6) por un topic, se toma una foto de la mesa y se responde **qué ficha del pool agarrar y dónde dejarla en la fila de juego**, en el marco del robot. Solo visión clásica (OpenCV), sin redes neuronales.

## TL;DR del flujo

```
pick_tile.py (robot) ── /domino/request  Int8 N ──►  node.py (visión, laptop con la cámara)
                                                      foto → ArUco → vistas cenitales del juego y del pool
                                                      → ¿N en un extremo del juego? → lugar de colocación
                                                      → ficha del pool con N más cercana al robot
pick_tile.py (robot) ◄── /domino/report  String JSON ──
   home → agarrar (encima, baja, cierra, sube) → girar la muñeca → colocar (encima, baja, abre, sube) → home
```

1. **Mesa**: con los ArUco 0, 1 y 2 y sus centros medidos con el robot se calcula una homografía imagen → mesa (en mm del robot). Solo se corrigen puntos con la lente, nunca la imagen entera.
2. **Vistas**: vista cenital de la zona de juego (`GAME_ZONE_ROBOT_MM`) y de la del pool (`POOL_ZONE_ROBOT_MM`) a 3 px/mm.
3. **Fichas**: Otsu y contornos; se aceptan los blobs del tamaño de una ficha (24×48 mm ± 25 %). Las fichas tienen que estar separadas unos mm: dos pegadas no se detectan.
4. **Puntos**: cada ficha se endereza, se busca la barra central (la fila más oscura) y en cada mitad se cuentan las manchas oscuras y redondas.
5. **Juego**: si la zona de juego está vacía, la primera ficha va a `GAME_START_ROBOT_MM` (centro de la mesa), acostada a lo largo de la fila. Si no, se mira la mitad exterior de la ficha más a la izquierda y de la más a la derecha (vista de la cámara). Si `N` no está en ninguna, no hay movimiento. Si está en las dos, gana el lugar más cercano al robot. El lugar = centro de la ficha del extremo + (48.5 mm + `PLACE_GAP_MM`) hacia afuera, siguiendo la fila.
6. **Pool**: entre las fichas que tienen `N`, la más cercana a la base del robot.
7. **Respuesta**: x, y (m) y yaw (rad) de la ficha a agarrar y del lugar donde dejarla, en el marco `world` del robot.

## Contrato de respuesta (`/domino/report`)

```json
{
  "number": 4,
  "found": true,
  "tile": [1, 4],
  "side": "right",
  "pick":  {"x": -0.3124, "y": 0.1960, "yaw": 1.5057},
  "place": {"x": -0.4127, "y": 0.3182, "yaw": -0.0109},
  "aruco_error_mm": 3.0,
  "message": null
}
```

| Campo | Qué es |
|---|---|
| `found` | `true` si `N` está en un extremo del juego **y** hay una ficha con `N` en el pool |
| `tile` | valores de la ficha del pool: `[mitad más cercana al robot, mitad más lejana]` |
| `side` | extremo del juego donde se coloca, visto desde la cámara: `left` / `right`; `center` si la fila estaba vacía |
| `pick.x`, `pick.y` | centro de la ficha del pool, m, frame `world` (= `base_link` en el 206) |
| `pick.yaw` | hacia dónde apunta **la mitad con `N`** ahora, rad en [−π, π) |
| `place.x`, `place.y` | centro del lugar donde va la ficha nueva |
| `place.yaw` | hacia dónde debe apuntar la mitad con `N` al dejarla (hacia la fila) |
| `aruco_error_mm` | error medio de los ArUco; si pasa de ~5 mm, revisar calibración |
| `message` | `null` si todo salió bien; si no, el motivo (N no está en los extremos, no hay ficha con N en el pool, faltan ArUco, cámara caída, N inválido) |

El robot agarra con los dedos cruzados a la ficha y gira la muñeca `place.yaw − pick.yaw` (por el camino corto) antes de soltarla. La `z` no viaja: la mesa es plana y la altura es una constante del lado del robot (`GRASP_Z_M` en `pick_tile.py`).

## Archivos

| Archivo | Qué hace |
|---|---|
| `config.py` | Todo lo medido a mano: ArUco en el marco del robot, zonas de juego y pool, holgura, cámara, topics |
| `geometry.py` | ArUco → homografía → vistas cenitales; corrección de paralaje por la altura de la ficha |
| `tiles.py` | Segmentación de fichas y conteo de puntos |
| `pick.py` | `find_pick(frame, n)`: extremos del juego, lugar de colocación y ficha del pool; CLI para probar con fotos |
| `node.py` | Nodo por rosbridge (roslibpy): escucha el número y publica el JSON |

## Uso

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows

# Probar con una foto (sin cámara ni ROS); --debug guarda las vistas del juego y del pool con las lecturas
python pick.py --image assets/lab-2026-12-03.jpg --number 5 --debug output/debug.png

# Nodo real: rosbridge corre en el contenedor del robot (puerto 9090)
python node.py --host <IP-laptop-robot>
python node.py --host <IP-laptop-robot> --image assets/lab-2026-12-03.jpg   # sin cámara
python node.py --host <IP-laptop-robot> --save output/trials                # guarda foto + JSON
```

En el lado del robot (`proyecto_robotica`, con `./start.sh` levantado):

```bash
./run.sh pick_tile.py 5 --dry-run     # pide el 5 y solo imprime las poses
./run.sh pick_tile.py --where         # dónde está tool0 ahora (para medir GRASP_Z_M)
./run.sh pick_tile.py 5               # pide, agarra y vuelve a home
```

Probar a mano sin el script del robot:

```bash
./ros.sh ros2 topic pub --once /domino/request std_msgs/msg/Int8 "{data: 5}"
./ros.sh ros2 topic echo /domino/report
```

## Qué se quitó respecto a `domino-vision-ur`

- `robot_side`, `n_position`, `gripper_yaw_deg`, `confidence`, las coordenadas en px y en mm de mesa: el JSON solo lleva lo que usa el robot.
- YOLO / SAM / `poc_nn`, `neural_tiles.py` y la opción `--vision nn`.
- Separación de cadenas y de fichas pegadas (las fichas del juego y del pool van separadas unos mm).
- Corrección de la imagen completa por lente (con el yaml actual se dobla en las esquinas).
- El marco "mesa" con su propio origen y el ajuste Kabsch mesa → robot: ahora todo está en el marco del robot.

## Pendiente de medir en el lab

1. **`PLACE_GAP_MM`** (visión, hoy 5 mm): si la ficha nueva empuja la fila, subirla; si queda un hueco grande, bajarla.
2. **`YAW_OFFSET_RAD`** (robot): si la pinza queda paralela a la ficha en vez de cruzada, poner `±π/2`.
3. **Precisión x, y**: con `--where`, centrar la pinza sobre una ficha y comparar con lo que da `pick.py` para esa foto.
4. **`ARUCO_ROBOT_MM`**: se midió con `wrist_3_link` sobre cada ArUco. Si se vuelve a calibrar, copiar los valores de `calibracion_robot.json` (en mm).
5. **Calibración de la lente**: las fotos del tablero de ajedrez casi no cubren las esquinas, que es donde están los ArUco. Repetirla con el tablero también en las esquinas bajaría el error de ~3–4 mm.
6. **Alcance**: el extremo derecho (vista de la cámara) de la fila puede quedar a más de 0.5 m de la base; `pick_tile.py` se niega a ir. Acercar la fila al robot o usar el otro extremo.
