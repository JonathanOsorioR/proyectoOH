# CVRP: solucionadores y evaluación

Proyecto Python reproducible para generar y evaluar soluciones del Problema de
Ruteo de Vehículos con Capacidad (CVRP). Incluye ILS, ILS especializada basada
en PyVRP, un algoritmo genético adaptado de la plantilla del proyecto y
recocido simulado, además de herramientas para validar y comparar resultados.

## Alcance y fuentes

### Fuentes oficiales y alcance

- La [página oficial de CVRPLib para CVRP](https://galgos.inf.puc-rio.br/cvrplib/index.php/en/cvrp)
  describe las variantes del problema y las convenciones por conjunto. Al
  revisarla, enumeraba 15 conjuntos y 376 instancias, con diferencias en
  redondeo de distancias y restricciones sobre el número de rutas.
- El repositorio de instancias de CVRPLib incluye ficheros `.vrp` con campos
  como `TYPE`, `DIMENSION`, `EDGE_WEIGHT_TYPE`, `CAPACITY`, coordenadas,
  demandas y depósito. Un ejemplo oficial es
  [P-n16-k8.vrp](https://github.com/vidalt/CVRPLIB/blob/main/P/Instances/P-n16-k8.vrp).
  Su comentario publica un valor óptimo de 450 para ese ejemplo.
- El [Solution-Checker de CVRPLib](https://github.com/vidalt/CVRPLIB/tree/main/Solution-Checker)
  valida visitas únicas y completas, capacidad de cada ruta y consistencia del
  costo declarado con el costo calculado. El formato de salida mostrado por
  [solution.jl](https://github.com/vidalt/CVRPLIB/blob/main/Solution-Checker/solution.jl)
  usa líneas `Route #N: ...` y `Cost ...`.
- El [README del verificador](https://github.com/vidalt/CVRPLIB/blob/main/Solution-Checker/README.md)
  documenta su ejecución en Julia. La opción `--tsp` usa Concorde para intentar
  mejorar cada ruta; no es necesaria para comprobar factibilidad.

El proyecto obtiene la mayoría de los conjuntos del repositorio GitHub y
descarga XL directamente desde CVRPLib oficial, porque esa familia aún no está
en el espejo GitHub. El banco local no representa necesariamente el listado
web completo ni su versión actual. Este benchmark tampoco equivale a una
participación en el BKS Challenge ni a una validación del verificador oficial.

- El banco local incluye las familias CVRP del repositorio de datos
  `A`, `B`, `DIMACS`, `E`, `F`, `Golden`, `Li`, `M`, `P`, `Taillard`, `X`,
  `XL` y `XML`, con hasta 10 instancias representativas por familia. `F` y `M`
  conservan todas las disponibles porque tienen menos de 10. Excluye `XXL` y
  no incluye instancias VRPTW.
- El lector usa [VRPLIB](https://github.com/PyVRP/VRPLIB) para leer pesos
  euclídeos y matrices explícitas `LOWER_ROW`/`FULL_MATRIX`; convierte índices
  de depósito/clientes al modelo interno. Para `EUC_2D`, aplica redondeo al
  entero más cercano salvo las familias CVRPLib no redondeadas `CMT`, `tai`,
  `Golden` y `Li`.
- La validación local comprueba cobertura, número exacto de rutas en los
  conjuntos CVRPLib que lo fijan, capacidad, costo y límites `DISTANCE` por ruta.
  No modela tiempos de servicio. Un formato de distancia que el parser no
  soporte se reporta como falla; no se omite silenciosamente.
- El CLI usa el baseline voraz y no garantiza el óptimo. El cuaderno compara
  ILS, ILS especializada, GA y recocido simulado; son heurísticas, no
  certificados de optimalidad.
- El evaluador compara con el costo de los `.sol` que acompañan las instancias.
  Los identifica como óptimos solo cuando el comentario de la instancia dice
  `Optimal value`; los demás se tratan como mejores soluciones conocidas.

## Qué recibe, produce y optimiza

- **Entrada:** un fichero `.vrp` CVRPLib con capacidad, demandas y distancias
  representadas por coordenadas o por una matriz explícita.
- **Salida:** una ruta por línea en el formato de CVRPLib, con los clientes
  (sin repetir el depósito), seguida del costo total.
- **Restricciones:** cada cliente se visita exactamente una vez, la suma de
  demandas en cada ruta no supera la capacidad y se respeta el número exacto de
  rutas en los conjuntos donde CVRPLib lo fija.
- **Objetivo:** minimizar la suma de las distancias definidas por la instancia,
  incluyendo ida y regreso al depósito.

El ejemplo oficial `P-n16-k8.vrp` indica óptimo 450 en su comentario. El fixture
pequeño reproducible para pruebas está en
[`tests/fixtures/tiny.vrp`](tests/fixtures/tiny.vrp).

## Formulación, restricciones e hibridación

Sea \(V=C\cup\{0\}\), donde \(C\) es el conjunto de clientes y \(0\) el depósito.
Cada arco \((i,j)\) tiene costo \(c_{ij}\), cada cliente \(i\) demanda \(q_i\),
y cada vehículo tiene capacidad \(Q\). Con \(x_{ijk}=1\) si el vehículo \(k\)
recorre el arco \((i,j)\), se minimiza \(\sum_{k}\sum_{(i,j)} c_{ij}x_{ijk}\),
sujeto a visitar cada cliente exactamente una
vez, conservar el flujo de las rutas, no superar \(Q\) por vehículo y regresar
al depósito. Para los conjuntos que fijan flota se usan exactamente \(K\)
rutas; si la instancia define `DISTANCE`, cada ruta también debe respetar ese
límite. La versión de decisión pregunta si existe una solución factible con
costo a lo sumo \(B\): es NP-completa, pues generaliza el TSP; la versión de
minimización es NP-difícil.

La representación del código es una lista de rutas. La cobertura se valida al
final y las restricciones duras de capacidad, flota y distancia se preservan
durante la búsqueda:

- `cvrp/neighborhood.py` genera movimientos factibles y contiene el Split
  dinámico. Si el baseline voraz devuelve una cantidad distinta de vehículos,
  `construir_solucion_inicial` prueba primero una partición exacta y después
  asignación *best-fit* multiarranque; esta reparación es constructiva, no otra
  metaheurística.
- ILS y recocido simulado operan sobre rutas factibles. La ILS alterna
  perturbación y búsqueda local; el recocido usa aceptación de Metrópolis y
  enfriamiento geométrico.
- El GA decodifica cada recorrido gigante mediante Split y descarta
  particiones no factibles. Su educación integra descenso local y aceptación de
  Metrópolis dentro del ciclo genético: es una hibridación de bajo nivel y
  secuencial (relay, LRH, en la taxonomía del curso).
- PyVRP es el método especializado: su búsqueda genética híbrida combina
  recombinación y búsqueda local; las rutas se vuelven a validar con las
  distancias originales antes de aceptarlas.

Los valores editables del notebook son parámetros iniciales para pruebas
piloto, no el resultado de una calibración formal. La rúbrica recomienda
comparar al menos 30 semillas; el valor inicial menor permite validar la
configuración rápidamente. Para resultados finales, fija el presupuesto,
registra el hardware y calibra parámetros aparte del conjunto de corridas de
evaluación. El AIC mostrado como referencia de la rúbrica usa \(p\), cantidad
de parámetros configurados, y \(m\), corridas con referencia, por instancia;
no se define cuando el ECM es cero y no sustituye un análisis estadístico.

## Instalación

Requiere Python 3.10 o posterior. El lector usa `vrplib`, el solver avanzado
usa [PyVRP](https://pyvrp.org/stable/) y los gráficos usan Matplotlib. Para el
notebook de análisis también se requieren IPython y pandas.

Desde la carpeta del proyecto, opcionalmente crea un entorno virtual e instala
el comando de consola:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Para abrir y ejecutar el notebook de análisis, instala además sus dependencias
opcionales:

```powershell
python -m pip install -e ".[notebook]"
```

Sin instalación, se puede ejecutar con `python -m cvrp`.

## Ejecutar

```powershell
python -m cvrp tests\fixtures\tiny.vrp
```

Guardar en un fichero `.sol`:

```powershell
python -m cvrp tests\fixtures\tiny.vrp --output solution.sol
```

El programa valida localmente las rutas antes de imprimirlas o guardarlas. No
sobrescribe un fichero de salida existente, salvo que se indique `--force`.
Después de instalar el paquete, también está disponible el comando:

```powershell
cvrp tests\fixtures\tiny.vrp --output solution.sol
```

## Pruebas y verificación

Ejecuta las pruebas incluidas:

```powershell
python -m unittest discover -s tests -v
```

Las pruebas comprueban cobertura, flota, capacidad, límites de distancia,
matrices explícitas, redondeo por familia, los módulos de las cuatro
metaheurísticas y el formato `.sol`.

## Descargar el banco local y evaluar soluciones

La descarga manual obtiene la mayoría de las instancias desde
[vidalt/CVRPLIB](https://github.com/vidalt/CVRPLIB), y la familia XL desde el
[catálogo oficial de CVRPLib](https://galgos.inf.puc-rio.br/cvrplib/index.php/en/cvrp/instances).
El cuaderno no descarga ni altera datos. Para reponer el banco local, limita la
descarga manual a 10 instancias por familia:

```powershell
python scripts\download_cvrplib.py --limit-per-family 10
```

Para descargar solo XL:

```powershell
python scripts\download_cvrplib.py --families XL --limit-per-family 10
```

Después, al modificar `solve(instance)` en `cvrp/solver.py`, ejecuta
`scripts/validate_solutions.py` desde VS Code (**Run Python File**) o:

```powershell
python scripts\validate_solutions.py
```

Por defecto procesa todas las instancias descargadas, muestra progreso,
fallas/no soportados, brechas por familia, mayores brechas y abre gráficos
agregados de brecha y uso de capacidad. No imprime miles de rutas en detalle.
Opciones útiles:

```powershell
# Muestra todas las rutas de cada instancia
python scripts\validate_solutions.py --verbose

# Ejecuta solo algunas familias o un subconjunto rápido
python scripts\validate_solutions.py --families P,Golden --limit 20 --no-plots

# Ejecuta una instancia XL con el notebook: FAMILIAS = ["XL"], LIMITE_INSTANCIAS = 1

# Descarga una instancia por familia para una prueba inicial
python scripts\download_cvrplib.py --limit-per-family 1

# Evalúa una instancia local o el fixture pequeño
python scripts\validate_solutions.py --instances-dir tests\fixtures --no-plots
```

La brecha se calcula respecto al óptimo o a la mejor solución publicada
disponible; una brecha contra una mejor solución conocida no demuestra
optimalidad. Los niveles excelente/buena/aceptable/mejorable (5%, 10%, 20%)
son umbrales orientativos del proyecto, no categorías oficiales de CVRPLib.
Las referencias personalizadas pueden agregarse en
`data/reference_values.json`.

El evaluador realiza verificación local. **No equivale a una aceptación del
verificador oficial**. El [Solution-Checker de CVRPLib](https://github.com/vidalt/CVRPLIB/tree/main/Solution-Checker)
está implementado en Julia; debe ejecutarse aparte sobre una solución cuando
se requiera esa comprobación oficial.

Las soluciones producidas aquí son heurísticas: el benchmark permite medir su
factibilidad y calidad frente a referencias, pero no garantiza el óptimo.

## Dónde modificar las metaheurísticas

Las implementaciones están organizadas en `cvrp/metaheuristicas/`, con un
archivo por método:

- `cvrp/metaheuristicas/MH_ils.py`: ILS propia, con perturbación y búsqueda local.
- `cvrp/metaheuristicas/MH_ils_especializada.py`: adaptador de PyVRP y validación
  de sus rutas.
- `cvrp/metaheuristicas/MH_genetico.py`: algoritmo genético adaptado de la plantilla, con ahorros,
  recorrido gigante, Split, cruce de orden, mutación y educación con recocido.
- `cvrp/metaheuristicas/MH_recocido_simulado.py`: aceptación de Metrópolis y
  enfriamiento geométrico.

Los métodos reciben una instancia y una semilla reproducible, además de
parámetros configurables. La lectura y representación están en
`cvrp/instance.py`; la validación de cobertura, capacidad, flota y distancia
está en `cvrp/validation.py`. Las implementaciones de las cuatro metaheurísticas
y sus alias de funciones están únicamente en `cvrp/metaheuristicas/`.

Abre [CVRP_Metaheuristicas_Evaluacion.ipynb](CVRP_Metaheuristicas_Evaluacion.ipynb)
desde VS Code y ejecuta las celdas en orden. En la primera celda se editan
`FAMILIAS`, `ALGORITMOS_ACTIVOS`, `N_CORRIDAS`, `SEMILLA_BASE` y `PARAMETROS`.
Puedes activar cualquier
subconjunto no vacío de las cuatro metaheurísticas; `Baseline voraz` está
disponible como comparación opcional. Cada corrida usa una semilla distinta.

El notebook lee datos locales y no descarga ni altera instancias. Presenta
factibilidad, costo, desviación estándar, varianza, ECM/RMSE y GAP, además de
resúmenes por familia, caja de GAP, convergencia, diversidad del GA, rutas,
mapa de calor de factibilidad, perfil de rendimiento y compromiso tiempo-GAP.
La visualización de rutas requiere coordenadas. Las referencias de mejor
solución conocida no certifican optimalidad.

Para modificar el solucionador predeterminado del programa, edita
`solve(instance)` en `cvrp/solver.py`; para una evaluación global por consola
también está disponible `scripts/validate_solutions.py`.

El GA de `cvrp/metaheuristicas/MH_genetico.py` conserva la estructura de la
plantilla base usada durante su desarrollo: ahorros, recorrido gigante,
partición dinámica en rutas factibles, cruce de orden, mutación, búsqueda local
y aceptación de Metrópolis. Se adapta a la matriz y restricciones de `Instance`
y no utiliza refinamiento PyVRP.

## Solver de alta calidad: PyVRP

`cvrp/metaheuristicas/MH_ils_especializada.py` adapta las instancias internas a PyVRP y escala las
distancias para su modelo entero, respeta la capacidad, el número de rutas de
los conjuntos fijos y las restricciones `DISTANCE`, y vuelve a validar las
rutas contra los pesos originales. En los conjuntos de flota libre no infiere
una restricción a partir del sufijo `-k` del nombre. La búsqueda se detiene por tiempo; el valor
predeterminado es un segundo por instancia. Para ampliar el presupuesto desde
Python:

```python
from cvrp.instance import load_instance
from cvrp.metaheuristicas.MH_ils_especializada import ils_especializada

instancia = load_instance("data/cvrplib/A/Instances/A-n32-k5.vrp")
rutas = ils_especializada(instancia, semilla=42, limite_tiempo_segundos=30)
```

PyVRP implementa búsqueda genética híbrida de alto rendimiento, con
refinamiento por búsqueda local, y suele
encontrar soluciones de gran calidad, pero el resultado depende del tiempo y la
semilla: no certifica el óptimo global. Véase el
[artículo de PyVRP](https://arxiv.org/abs/2403.13795) y su
[documentación](https://pyvrp.org/stable/).

## Referencias y asistencia con IA

- Dolan, E. D., y Moré, J. J. (2002). “Benchmarking optimization software with
  performance profiles”. *Mathematical Programming*, 91, 201–213.
  [doi:10.1007/s101070100263](https://doi.org/10.1007/s101070100263).
- Kirkpatrick, S., Gelatt, C. D., y Vecchi, M. P. (1983). “Optimization by
  Simulated Annealing”. *Science*, 220(4598), 671–680.
  [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671).
- Wouda, N. A., Lan, L., y Kool, W. (2024). “PyVRP: a high-performance VRP
  solver package”. *INFORMS Journal on Computing*.
  [doi:10.1287/ijoc.2023.0055](https://doi.org/10.1287/ijoc.2023.0055).
- La formulación y los datos del benchmark se basan en CVRPLIB; las fuentes
  oficiales se enlazan en [Alcance y fuentes](#alcance-y-fuentes).

Se usó GitHub Copilot (Copilot SDK en VS Code) como asistencia para revisar,
refactorizar y probar el código. Las decisiones de diseño y los resultados
deben validarse con las pruebas y el protocolo experimental descritos arriba.

Los resultados dependen del presupuesto, la semilla y las instancias
seleccionadas; toda comparación debe conservar esa configuración junto con sus
métricas y no debe presentarse como garantía de optimalidad.
