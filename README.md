# domino-pick-vision

Versión mínima de la visión del dominó: llega un número `N` (0–6) por un topic, se toma una foto de la mesa y se responde **qué ficha del pool agarrar y dónde está en el marco del robot**. Solo visión clásica (OpenCV), sin redes neuronales, sin fila de juego y sin colocación.

## TL;DR del flujo

```
pick_tile.py (robot) ── /domino/request  Int8 N ──►  node.py (visión, laptop con la cámara)
                                                      foto → ArUco → vista cenital del pool
                                                      → fichas → puntos → la que tiene N y
                                                        está más cerca del robot
pick_tile.py (robot) ◄── /domino/report  String JSON ──
        home → encima de la ficha → baja → cierra → sube → home
```

1. **Mesa**: con los ArUco 0, 1 y 2 y sus centros medidos con el robot se calcula una homografía imagen → mesa (en mm del robot). Solo se corrigen puntos con la lente, nunca la imagen entera.
2. **Pool**: se genera una vista cenital solo de la zona del pool (`POOL_ZONE_ROBOT_MM`) a 3 px/mm.
3. **Fichas**: Otsu y contornos; se aceptan los blobs del tamaño de una ficha (24×48 mm ± 25 %).
4. **Puntos**: cada ficha se endereza, se busca la barra central (la fila más oscura) y en cada mitad se cuentan las manchas oscuras y redondas.
5. **Elección**: entre las fichas que tienen `N` en alguna mitad, la más cercana a la base del robot.
6. **Respuesta**: centro de la ficha (x, y en metros) y dirección de su eje largo (yaw en rad), todo en el marco `world` del robot.

## Contrato de respuesta (`/domino/report`)

```json
{
  "number": 5,
  "found": true,
  "tile": [6, 5],
  "pick": {"x": -0.2304, "y": 0.2079, "yaw": -1.5708},
  "aruco_error_mm": 3.8,
  "message": null
}
```

| Campo | Qué es |
|---|---|
| `found` | `true` si hay una ficha con `N` en el pool |
| `tile` | valores de la ficha: `[mitad más cercana al robot, mitad más lejana]` |
| `pick.x`, `pick.y` | centro de la ficha en m, frame `world` (= `base_link` en el 206) |
| `pick.yaw` | dirección del eje largo de la ficha en rad, en [−π/2, π/2) (la pinza cierra en perpendicular) |
| `aruco_error_mm` | error medio de los ArUco; si pasa de ~5 mm, revisar calibración |
| `message` | `null` si todo salió bien; si no, el motivo (faltan ArUco, no hay ficha con N, cámara caída, N inválido) |

La `z` no viaja: la mesa es plana y la altura de agarre es una constante del lado del robot (`GRASP_Z_M` en `pick_tile.py`).

## Archivos

| Archivo | Qué hace |
|---|---|
| `config.py` | Todo lo medido a mano: ArUco en el marco del robot, zona del pool, cámara, topics |
| `geometry.py` | ArUco → homografía → vista cenital del pool; corrección de paralaje por la altura de la ficha |
| `tiles.py` | Segmentación de fichas y conteo de puntos |
| `pick.py` | `find_pick(frame, n)` y CLI para probar con fotos |
| `node.py` | Nodo por rosbridge (roslibpy): escucha el número y publica el JSON |

## Uso

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows

# Probar con una foto (sin cámara ni ROS); --debug guarda la vista del pool con las lecturas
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

- Fila de juego, extremos, lado izquierdo/derecho, `place_robot_mm`, `place_rotation_deg`, `n_position`.
- YOLO / SAM / `poc_nn`, `neural_tiles.py` y la opción `--vision nn`.
- Separación de cadenas y de fichas pegadas (en el pool las fichas van separadas).
- Corrección de la imagen completa por lente (con el yaml actual se dobla en las esquinas).
- El marco "mesa" con su propio origen y el ajuste Kabsch mesa → robot: ahora todo está en el marco del robot.

## Pendiente de medir en el lab

1. **`GRASP_Z_M`** (robot): poner los dedos alrededor de una ficha en freedrive y leer la `z` con `--where`. El valor actual (0.25 m) es seguro: la pinza se queda en el aire.
2. **`YAW_OFFSET_RAD`** (robot): si la pinza queda paralela a la ficha en vez de cruzada, poner `±π/2`.
3. **Precisión x, y**: con `--where`, centrar la pinza sobre una ficha y comparar con lo que da `pick.py` para esa foto.
4. **`ARUCO_ROBOT_MM`**: se midió con `wrist_3_link` sobre cada ArUco. Si se vuelve a calibrar, copiar los valores de `calibracion_robot.json` (en mm).
5. **Calibración de la lente**: las fotos del tablero de ajedrez casi no cubren las esquinas, que es donde están los ArUco. Repetirla con el tablero también en las esquinas bajaría el error de ~3–4 mm.
