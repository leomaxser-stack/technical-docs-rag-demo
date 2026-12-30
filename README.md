# Asistente RAG para documentación técnica

[Read in English](README.en.md)

Este repositorio público reproduce un sistema RAG (Generación Aumentada por Recuperación, donde el código busca registros indexados antes de que la IA redacte la respuesta) diseñado y probado para una empresa industrial anónima fabricante y distribuidora de componentes técnicos. Su archivo real supera los 500 PDF entre fichas técnicas, planos, catálogos y formularios en blanco, y un piloto interno de 50 páginas (43 PDF) lo validó frente a claves bloqueadas y verificadas por personas. Para proteger la confidencialidad, este repositorio contiene cero archivos reales y usa el conjunto 100% sintético NovaSeal Industrial (15 documentos, 16 páginas y 155 registros extraídos). Funciona sin conexión en Python puro y SQLite FTS5 sin claves de API, y admite un modo opcional en vivo bajo Zero Data Retention (ZDR, una política que no guarda ni entrena con tus consultas). La IA actúa solo como investigadora con 5 herramientas fijas de solo lectura, mientras Python y SQLite aplican permisos, verifican números e IDs de registro, adjuntan avisos de documentos y generan enlaces a PDF y PNG.

## Cómo fluyen los datos

El sistema separa la indexación offline del ciclo de consultas en vivo para que el modelo de IA nunca toque archivos en bruto ni escriba SQL.

```mermaid
flowchart TD
    subgraph Offline["Indexación offline"]
        Src["JSON del extractor, selection.json y corpus_config.json"] --> Corp["corpus.py (normalización, fechas y avisos por rol)"]
        Corp --> Build["store.py (construcción atómica en data/demo.sqlite)"]
        Build --> DB["SQLite (?mode=ro) con FTS5 y visible(role, page_id)"]
    end

    subgraph Live["Ciclo de consulta en vivo"]
        UI["Navegador POST /api/chat"] --> HTTP["web.py (CSRF, CSP con nonce, tope 32 KB y lista blanca JSON)"]
        HTTP --> Pre["chat.py (precheck de códigos de 10 dígitos)"]
        Pre --> Loop["Hasta 5 rondas de herramientas y respuesta final en JSON estricto"]
        Loop --> Verify["Evidence nuevo, avisos de páginas citadas y enlaces en Python"]
        Verify --> Mem["Memoria en RAM del servidor de 5 turnos deque(maxlen=5)"]
    end

    DB -.-> Pre
    DB -.-> Loop
    DB -.-> Verify
```

La tabla siguiente rastrea los pasos que ejecuta el servidor para `"We need a food-grade belt for a hot bakery line"` con el rol **General**.

| Paso | Acción | Resultado |
| --- | --- | --- |
| Ronda 1 | Llama a `search_values(value="bakery")` y `search_pages(text="belt")`. | Devuelve 6 coincidencias de valor y 5 páginas de bandas visibles para **General**. |
| Ronda 2 | Llama a `search_values` por `"operating temperature"` en esas 5 páginas y por `"FDA"`. | Devuelve 4 registros de temperatura y 3 registros FDA, incluido `F.D.A.` tras normalizar acrónimos con puntos. |
| Ronda 3 | Llama a `get_page_records` en las 3 fichas de panadería para aplicación, contacto alimentario y temperatura. | Devuelve 21 registros verificados, incluido `-40 to 425 °F` en `NSB-400F`. |
| Verificación Python | Comprueba el objeto `Evidence` del turno, limpia URLs y arma metadatos. | Confirma cada `record_id` y cada número, elimina enlaces en el texto, carga avisos solo de páginas citadas y crea enlaces `/files/` y `/pages/`. |
| Interfaz | Renderiza la respuesta JSON verificada en el navegador. | Muestra las 3 bandas con `°F` sin convertir, 9 registros verificados, 3 botones de PDF y vista previa y la traza desplegable de herramientas. |

## Ejemplos de la interfaz

Las cuatro capturas provienen de la aplicación web local sobre el conjunto sintético NovaSeal Industrial. La interfaz y los datos ficticios de la demo están en inglés para que cualquier revisor pueda probar el flujo completo sin conexión.

### Búsqueda abierta con unidades mezcladas y traza de herramientas

La pregunta sobre la banda para panadería caliente ejecuta 3 rondas con 5 llamadas a herramientas y devuelve 3 bandas NovaSeal verificadas (`NSB-210` y `NSB-145` en `°C`, además de `NSB-400F` en `°F` sin convertir) junto a 9 registros verificados, enlaces a fuentes y la traza desplegada.

![Captura de búsqueda abierta sobre banda para panadería caliente con tres bandas NovaSeal, grados Fahrenheit sin convertir y traza de tres rondas](docs/images/01-vague-bakery-query.png)

### Conflictos en la misma hoja y aviso de revisión antigua por rol

La junta `NSG-704` muestra avisos de conflicto para Material (`EPDM Rubber` y `Viton Fluoroelastomer`) y Color (`Black` y `Rust Brown`) sin elegir un ganador, mientras que el sello de eje `8810400215` marca `Rev A` como revisión antigua hacia `Rev B` (`2025-09-22`) sin exponer el documento restringido `Rev C Prototype`.

![Captura de aviso de conflicto en la junta NSG-704 y aviso de revisión antigua en el sello de eje 8810400215 con enlaces a fuentes](docs/images/02-conflict-and-older-version.png)

### Aclaración de errores tipográficos y seguimiento verificado

Cuando un usuario escribe `"Hearthston Bakery"`, `suggest_similar` responde `"Did you mean Hearthstone Bakery Co.?"` sin exponer especificaciones. Al responder `"Yes"`, el asistente usa 1 turno de memoria más nuevas llamadas a herramientas y devuelve 13 registros verificados para `NSB-210` y `NSB-145`.

![Captura de aclaración tipográfica para Hearthston Bakery seguida de respuesta Yes con un turno de memoria y nuevas llamadas a herramientas](docs/images/03-typo-clarification-followup.png)

### Cambio de rol, borrado de memoria y desbloqueo de documentos restringidos

Al cambiar el selector de **General** (13 de 16 páginas visibles) a **Engineering** (las 16 páginas visibles), el servidor borra la memoria (`Memory turns used: 0`), rota el identificador de conversación y desbloquea la especificación restringida `NSX-900-PRO`.

![Captura del cambio al rol Engineering con borrado de memoria en el servidor y desbloqueo de NSX-900-PRO](docs/images/04-role-switch-engineering.png)

## Herramientas, seguridad y decisiones técnicas

Cada herramienta en `rag_demo/tools.py` aplica validación estricta de esquema JSON (`additionalProperties: false`) y devuelve errores estructurados al modelo si recibe argumentos inválidos.

| Herramienta | Propósito | Regla clave de seguridad |
| --- | --- | --- |
| `search_pages` | Busca páginas visibles con palabras clave FTS5, códigos, metadatos o `doc_type`. | Exige al menos un filtro buscable, exige coincidencia exacta en `page_codes` para códigos numéricos, hace `JOIN` con `visible` y limita a 25 páginas. |
| `search_values` | Busca filas extraídas de propiedad y valor, con filtro opcional por `page_ids` o `doc_type`. | Exige `property` o `value` buscable, hace `JOIN` con `visible` en cada fila y limita la salida a 50 filas. |
| `get_page_records` | Lee metadatos completos, avisos filtrados por rol y registros de 1 a 5 páginas. | Tope duro de 5 páginas y 120 registros (`MAX_RECORDS_PER_READ`), hace `JOIN` con `visible` y reporta de forma idéntica IDs faltantes o restringidos en `not_found`. |
| `suggest_similar` | Propone coincidencias ortográficas cercanas del vocabulario visible cuando una búsqueda exacta devuelve cero filas. | Rechaza 6 o más dígitos seguidos (`LONG_DIGITS`), omite códigos solo numéricos, exige similitud mínima de `0.75` y limita a 5 sugerencias. |
| `count_summary` | Devuelve conteos exactos de documentos y páginas con SQL `GROUP BY` por variantes escritas. | Traduce `group_by` con una lista blanca fija (`_GROUP_SPECS`), hace `JOIN` con `visible` y evita aritmética del LLM. |

Cuatro fronteras técnicas aplican el aislamiento de datos y la verificación de hechos:

- **SQLite en solo lectura y servidor HTTP endurecido.** `Store` abre `data/demo.sqlite` con `?mode=ro` y hace `JOIN` con `visible(role, page_id)` en todas las consultas y en cada petición de archivo a `/files/` y `/pages/`. `web.py` escucha solo en `127.0.0.1` y valida `Host`, `Origin`, cookies `HttpOnly; SameSite=Strict`, protección CSRF (falsificación de peticiones entre sitios) con `X-Demo-Token` y cabeceras estrictas CSP (política de seguridad de contenido) con nonce. También impone un límite de 32 KB y listas blancas JSON que rechazan campos `history` o `role` enviados por el cliente.
- **Precheck de códigos numéricos de 10 dígitos.** Antes de llamar a cualquier modelo, `chat.py` busca códigos numéricos de 10 dígitos y consulta `visible_item_codes(role, codes)`. Los códigos inexistentes y los restringidos (como `8890550099` bajo **General**) devuelven respuestas `status="not_found"` idénticas con cero llamadas al modelo para evitar fugas de existencia.
- **Objeto `Evidence` nuevo y verificación asimétrica.** Cada turno crea un objeto `Evidence` vacío que omite `ID_FIELDS` internos para que los dígitos de un identificador nunca validen mediciones inventadas. `unverified_numbers()` valida cada número del texto frente a las salidas de herramientas del turno actual y las preguntas previas del usuario, pero bloquea números e IDs de registro que solo aparecieron en respuestas previas del asistente. Si falla una comprobación, el servidor fija `status="unverified"`, oculta el texto en `Reply.hidden`, elimina URLs y muestra hasta 60 registros recuperados.
- **Memoria en RAM del servidor de 5 turnos.** Las sesiones viven en RAM dentro de un `OrderedDict` (máximo 20 sesiones) con una cola `deque(maxlen=5)` de pares verificados `(question, answer)` en texto plano y sin JSON bruto de herramientas. Cambiar de rol o iniciar una conversación nueva borra el historial, rota `conversation_id` y devuelve `status="discarded"` para cualquier petición tardía en curso.

La tabla siguiente resume las decisiones técnicas principales y cómo escalan por encima de 500 documentos.

| Decisión | Por qué se eligió | Siguiente paso a 500+ documentos |
| --- | --- | --- |
| Un solo extractor visual (en lugar de dos modelos visuales) | Reduce a la mitad el coste y la latencia con un esquema JSON único por página, mientras las comprobaciones deterministas frenan errores de redacción. | Añadir una segunda pasada selectiva o una cola de revisión humana para escaneos tenues y notas manuscritas. |
| SQLite FTS5 y 5 herramientas fijas (en lugar de búsqueda vectorial o SQL generado) | Los `JOIN` relacionales aplican visibilidad por rol, coincidencia exacta de códigos y conteos SQL `GROUP BY` en un archivo local sin riesgo de inyección SQL. | Mantener SQLite como fuente de verdad y añadir sinónimos del dominio o embeddings híbridos que alimenten las mismas herramientas verificadas. |
| Biblioteca estándar de Python (en lugar de LangChain) | Cero dependencias en tiempo de ejecución en `pyproject.toml` y control total sobre seguridad HTTP, esquemas estrictos y verificación en 8 módulos núcleo. | Conservar el núcleo de verificación en Python y colocar delante un servidor web ASGI estándar o un proxy inverso. |
| Ventana RAM de 5 turnos `deque(maxlen=5)` (en lugar de resúmenes IA o base de datos) | Presupuesto de tokens predecible, cero deriva por resúmenes, borrado instantáneo al cambiar de rol y cero consultas sensibles en disco. | Mover el estado de sesión a Redis cifrado con expiración TTL (tiempo de vida) por rol y `conversation_id` en despliegues con varios procesos. |
| ZDR estricto y reserva de coste en el peor caso (en lugar de enrutamiento estándar) | `OpenRouterZDRModel` verifica listados ZDR y rechaza `safety_retention`, mientras `SpendLedger.reserve()` bloquea el coste máximo antes de cada llamada de red. | Combinar acuerdos ZDR empresariales con libros de gasto por equipo y reinicios automáticos de presupuesto. |

## Resultados del piloto interno (anonimizados)

Las cifras medidas provienen del piloto interno privado de 50 páginas (43 PDF) evaluado frente a claves de respuesta bloqueadas y verificadas por personas. Este repositorio público contiene cero archivos privados.

| Métrica | Línea base anterior de dos llamadas | Arquitectura de herramientas en rondas |
| --- | --- | --- |
| Conjunto de regresión bloqueado (Q01 a Q30) | 28 de 30 | 28 de 30 |
| Nuevos escenarios de negocio (B01 a B11) | No soportado | 11 de 11 |
| Precisión combinada | 28 de 30 (solo regresión) | 39 de 41 |
| Fugas restringidas y URLs en texto | 0 fugas, 0 URLs | 0 fugas, 0 URLs |
| Latencia mediana y coste medio | 3.4 s, $0.0028 | 5.0 s, $0.0048 |

El gasto total de evaluación fue de $0.2032 bajo un tope de $0.50, y la prueba en vivo de la interfaz gastó $0.0501 bajo un tope de $0.15. Los 2 fallos externos en Q01 a Q30 vinieron de un bloqueo del filtro de contenido del proveedor ante una trampa de inyección de instrucciones y de un par de valores escritos a mano que el extractor previo omitió.

Leonardo diseñó la arquitectura, el modelo de permisos, las reglas de calidad de datos, los escenarios de evaluación y las pruebas en vivo, e implementó el repositorio con herramientas de programación con IA generativa.

## Inicio rápido y verificación

El modo demo offline necesita Python 3.11 o superior, cero paquetes externos y ninguna clave de API.

1. Construye `data/demo.sqlite` (15 documentos, 16 páginas y 155 registros, con 13 visibles en `general` y 16 en `engineering`):

```bash
python3 -m rag_demo build
```

2. Inicia el servidor web local en modo demo offline:

```bash
python3 -m rag_demo serve
```

3. Abre `http://127.0.0.1:8768/` en tu navegador local.

Para ejecutar el modo opcional en vivo bajo Zero Data Retention (ZDR) con un tope de gasto de `$0.15`, aporta una clave de OpenRouter o de un endpoint compatible con OpenAI:

```bash
OPENROUTER_API_KEY=your-key python3 -m rag_demo serve --mode openrouter --profile openrouter-gpt --limit 0.15
OPENAI_API_KEY=your-key python3 -m rag_demo serve --mode openai --limit 0.15
```

Para regenerar el corpus sintético NovaSeal, actualizar las 4 capturas Retina (requiere Chromium local) y ejecutar las 112 pruebas `pytest`, el linter, la comprobación de formato y el escáner de privacidad:

```bash
pip install pytest ruff Pillow
python3 scripts/generate_corpus.py
python3 -m rag_demo build
python3 scripts/capture_screenshots.py
pytest -q
ruff check rag_demo scripts tests
ruff format --check rag_demo scripts tests
python3 scripts/privacy_check.py
```

Publicado bajo la licencia MIT. Consulta [LICENSE](LICENSE).
