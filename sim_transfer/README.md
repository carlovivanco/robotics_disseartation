# Probar la política (dagger7) fuera de MuJoCo

Verificado: `policy_core.py` reproduce la observación y la acción del entorno MuJoCo (`python sim_transfer/test_core.py ~/runs/dagger7/final.pt`).
`gazebo/world_bolt.sdf` es SDF válido (`gz sdf -k`).

## Resultados de las pruebas (2026-11-09, dagger7, estado real del perno, sin YOLO)
- **Gazebo (headless):** el lazo completo funciona (FR3 + ik_node + policy_node). El efector llega al perno, cicla la pinza y gira el perno en el sentido de desatornillar:
  en ~5 min de reloj, hinge ≈ -1.0 rad (0.16 vueltas), slide 1.9 mm de 30. NO hay éxito; muy lento (IK + control de posición en vez de OSC, máquina cargada).
- **Isaac Sim 6.0.1 (headless):** arranca, publica /joint_states y /bolt/joint_states, y el ik_node mueve el brazo. Arreglos hechos: Isaac no publica velocidades
  (policy_node las estima por diferencias finitas) y el perno giraba solo por una bisagra mal alineada y sin amortiguar (corregido; queda un offset de hinge ≈ 0.36 rad al arrancar).
  La política NO completa la aproximación: se queda parada con eef ≈ (0.11, 0.097, 0.90) y acción constante (+x, +z).
  Diagnóstico (2026-11-09): el brazo SÍ sigue objetivos en aire libre (2 mm de error desde casa), y el desfase de hinge NO es la causa (con `--hinge-offset 0.36` se queda igual).
  Cerca del perno el brazo deja de responder a objetivos pequeños (-2 cm en z: sin movimiento en 12 s) sin avisos de "unreachable" del ik_node. Hipótesis abierta: contacto/atasco del gripper con
  la geometría supuesta del perno (mango, base cinemática) o límite de la IK. No comprobado: la cámara headless de Isaac devuelve imagen negra, así que no hay captura de la escena.

## Gazebo
```
source /opt/ros/jazzy/setup.bash && source <panda_ws>/install/setup.bash
ros2 launch sim_transfer/gazebo/demo_bolt.launch.py          # usa fr3 + ik_node + controllers.yaml de TeamProject
python3 sim_transfer/policy_node.py --ckpt ~/runs/dagger7/final.pt   # en otra terminal (python con torch)
```
## Isaac Sim
`ros2 launch sim_transfer/isaac/demo_bolt.launch.py` y el mismo `policy_node.py`.

## Marco de referencia
Mundo Gazebo/Isaac = mundo MuJoCo desplazado +0.21 en x (robot en (-0.35,0,0.912), mesa 0.82, agujero del perno en (0.34,0.10,0.85)).
`policy_node` trabaja en MuJoCo-world = fr3_link0 + (-0.56,0,0.912). El perno publica solo `bolt_hinge`; el nodo calcula
`slide = -0.012·hinge/2π` (el perno visual no sube en Gazebo/Isaac; el estado sí).

## Riesgos conocidos (calibrar antes de fiarse del resultado)
- Geometría del mango del perno: supuesta (barra 12×45×12 mm), no copiada del asset de robosuite.
- `--eef-yaw`: giro entre el frame del TCP del FR3 y el `eef` de robosuite (por defecto 0); y offset TCP vs grip_site.
- La política se entrenó con OSC; aquí el brazo va por IK + control de posición (más lento/suave) y FR3 ≠ Panda en cinemática y límites.
- Política dagger7 (sin liberar la rosca); dagger8 (levanta 8 cm) requiere el mecanismo de liberación, no modelado aquí.
- YOLO no está en este lazo: se usa el estado real del perno. Fricción/contacto del agarre en Gazebo/Isaac sin ajustar.
