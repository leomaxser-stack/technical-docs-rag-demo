# Asistente RAG para documentación técnica

[Read in English](README.en.md)

Este repositorio público es una demostración de portafolio que reproduce la arquitectura real diseñada y probada para una empresa industrial fabricante y distribuidora de componentes técnicos. Su archivo técnico real supera los 500 archivos PDF entre fichas técnicas, planos de producto, catálogos multi-producto y formularios en blanco. Un piloto interno de 50 páginas (43 PDF técnicos) validó esta arquitectura frente a claves de respuesta bloqueadas y verificadas por personas. Para proteger la confidencialidad de la empresa, este repositorio contiene cero archivos reales y reemplaza todos los datos privados por un conjunto ficticio 100% sintético llamado NovaSeal Industrial (15 documentos, 16 páginas y 155 registros extraídos). La interfaz y los datos sintéticos están en inglés para que cualquier revisor pueda probar el asistente sin conexión y sin claves de API. El sistema funciona en Python puro y SQLite FTS5 con verificación determinista, y admite llamadas opcionales en vivo a un modelo de lenguaje grande (LLM) bajo Zero Data Retention (ZDR, una política del proveedor que no guarda ni entrena con tus consultas).

Ir a una sección:

- [Parte 1. Resumen para reclutadores y lectores no técnicos](#parte-1-resumen-para-reclutadores-y-lectores-no-técnicos)
- [Parte 2. Arquitectura técnica para gerentes de ingeniería y desarrolladores](#parte-2-arquitectura-técnica-para-gerentes-de-ingeniería-y-desarrolladores)
- [Inicio rápido](#inicio-rápido)

## Parte 1. Resumen para reclutadores y lectores no técnicos

Esta sección explica el problema de negocio, la idea central, los ejemplos de la interfaz en vivo y los resultados medidos del piloto en español claro.

### El problema de negocio

Esta arquitectura resuelve un problema diario en una empresa industrial fabricante y distribuidora de componentes técnicos. Su archivo técnico real reúne más de 500 archivos PDF desordenados que mezclan fichas técnicas de una página, planos de producto, catálogos multi-producto y formularios de alta en blanco. Un piloto interno de 50 páginas (43 PDF técnicos) validó el sistema frente a claves de respuesta verificadas por personas. Para proteger la confidencialidad de la empresa, este repositorio público excluye todos los documentos reales y usa en su lugar el conjunto sintético NovaSeal Industrial.

Los archivos técnicos reales presentan varios riesgos diarios. Una misma hoja puede mostrar dos valores contradictorios para la misma pieza. Las revisiones antiguas conviven en la misma carpeta con versiones nuevas. Algunas fichas reportan grados Celsius (`°C`) mientras otras reportan grados Fahrenheit (`°F`). Los usuarios escriben nombres de clientes con errores tipográficos, y varios documentos confidenciales están restringidos al personal de Ingeniería.

Los chatbots estándar manejan mal estos archivos. Inventan números faltantes, mezclan archivos restringidos en búsquedas generales o convierten unidades en silencio y añaden errores de redondeo.

### IA como investigadora, Python y SQLite como guardia de seguridad

Este proyecto usa RAG (Generación Aumentada por Recuperación, del inglés *Retrieval-Augmented Generation*). En un sistema RAG, el código busca primero en un índice privado de documentos y envía al modelo de IA solo los hechos encontrados para que responda con registros reales en lugar de memoria.

El asistente consulta SQLite (una base de datos relacional autónoma guardada en un solo archivo local) y FTS5 (*Full-Text Search* versión 5, el motor integrado de SQLite para búsquedas rápidas por palabra y por prefijo). El modelo de IA accede a la base de datos mediante uso de herramientas (*tool calling*), un ciclo estructurado donde el modelo pide al servidor que ejecute funciones fijas de búsqueda y espera filas reales antes de redactar una respuesta. Cada comprobación funciona como verificación determinista, es decir, código fijo en Python que produce siempre la misma decisión de aprobado o rechazado con las mismas entradas sin pedir opinión a otro modelo de IA.

La separación de responsabilidades se mantiene estricta:

- El modelo de IA nunca ve archivos restringidos ni escribe consultas de base de datos. Solo puede llamar a 5 herramientas fijas de solo lectura.
- Python y SQLite aplican cada regla de permisos en todas las consultas a la base de datos y en todas las peticiones de archivos.
- Python comprueba cada identificador de registro citado y cada número frente a las salidas de herramientas del turno actual antes de mostrar el texto en pantalla.
- Python elimina cualquier URL o ruta de archivo que escriba el modelo, adjunta avisos del documento de forma automática y genera todos los enlaces clicables a los PDF y vistas previas de página.

### Ejemplos reales de la interfaz

Las cuatro capturas siguientes provienen de la aplicación web en vivo ejecutada en local sobre el conjunto 100% sintético NovaSeal Industrial. La interfaz y los documentos ficticios de la demo están en inglés para que cualquier revisor pueda probar el flujo real sin conexión.

#### Búsqueda abierta con unidades mezcladas y traza de herramientas en vivo

Una pregunta abierta (`"We need a food-grade belt for a hot bakery line"`) dispara 3 rondas de búsqueda con 5 llamadas a herramientas. El asistente devuelve las 3 bandas coincidentes de NovaSeal (`NSB-210` en `°C`, `NSB-145` en `°C` y `NSB-400F` en `°F` sin convertir). La tarjeta de respuesta muestra la insignia verde esmeralda **Verified**, 9 registros verificados, botones clicables de fuentes y la traza desplegada de llamadas a herramientas.

![Consulta abierta sobre banda para panadería caliente con tres bandas NovaSeal coincidentes, grados Fahrenheit sin convertir y traza de tres rondas](docs/images/01-vague-bakery-query.png)

#### Contradicciones en la misma hoja y avisos de revisión antigua según el rol

En la junta `NSG-704`, Python adjunta un aviso rojo **CONFLICT** para Material (`EPDM Rubber` frente a `Viton Fluoroelastomer`) y para Color (`Black` frente a `Rust Brown`). La respuesta muestra ambos valores uno al lado del otro sin elegir un ganador. En el sello de eje `8810400215`, Python compara fechas entre páginas visibles y adjunta el aviso **OLDER REVISION** en `Rev A` apuntando a `Rev B` (`2025-09-22`). Con el rol **General**, `Rev B` no muestra ningún aviso de revisión antigua porque `Rev C Prototype` está restringido a **Engineering**.

![Aviso de conflicto para la junta NSG-704 y aviso de revisión antigua para el sello de eje 8810400215 con enlaces a las fuentes](docs/images/02-conflict-and-older-version.png)

#### Aclaración de errores tipográficos y seguimiento verificado

Cuando un usuario pregunta por el cliente mal escrito `"Hearthston Bakery"`, el asistente ejecuta `suggest_similar`. Devuelve una tarjeta **Clarify** que pregunta `"Did you mean Hearthstone Bakery Co.?"` con 0 filas de registros y cero especificaciones expuestas. Cuando el usuario responde `"Yes"`, el asistente usa 1 turno de memoria para resolver el nombre del cliente. A continuación ejecuta nuevas llamadas a `search_pages` y `get_page_records` y devuelve 13 registros verificados para `NSB-210` y `NSB-145`.

![Aclaración tipográfica para Hearthston Bakery seguida de confirmación Yes respondida con un turno de memoria y llamadas nuevas a herramientas](docs/images/03-typo-clarification-followup.png)

#### Cambio de rol, borrado de memoria en el servidor y desbloqueo de documentos restringidos

Cambiar el selector de rol de **General** (13 de 16 páginas visibles) a **Engineering** (las 16 páginas visibles) borra la memoria del servidor (`Memory turns used: 0`) y rota el identificador de conversación. El rol **Engineering** desbloquea entonces la especificación restringida `NSX-900-PRO` (`Prototype Aramid Expansion Joint` para `Apex Defense Dynamics`).

![Cambio al rol Engineering con borrado de la memoria del servidor y desbloqueo de la especificación restringida NSX-900-PRO](docs/images/04-role-switch-engineering.png)

### Recorrido paso a paso con la pregunta de la banda para panadería caliente

La tabla siguiente rastrea cada paso que ejecuta el servidor para `"We need a food-grade belt for a hot bakery line"` con el rol **General**.

| Paso | Acción | Salida |
| --- | --- | --- |
| Ronda 1 | Llama a `search_values(value="bakery")` y `search_pages(text="belt")`. | Devuelve 6 coincidencias de valor y 5 páginas de bandas visibles para **General**. |
| Ronda 2 | Llama a `search_values(property="operating temperature", page_ids=["a1010001-p1", "a1010002-p1", "a1010003-p1", "a1010004-p1", "e5050002-p1"])` y `search_values(value="FDA")`. | Devuelve 4 registros de temperatura de operación en páginas candidatas y 3 registros FDA de contacto alimentario, incluido `F.D.A.` encontrado tras normalizar acrónimos con puntos. |
| Ronda 3 | Llama a `get_page_records(page_ids=["a1010001-p1", "a1010002-p1", "a1010003-p1"], properties=["application", "food grade", "operating temperature"])`. | Devuelve 21 registros verificados de las 3 fichas de bandas para panadería, incluido `-40 to 425 °F` en `NSB-400F`. |
| Verificación determinista en Python | Comprueba el objeto `Evidence` nuevo del turno, limpia enlaces y arma metadatos. | Confirma que cada `record_id` citado salió en este turno, confirma que cada número (`140`, `180`, `125`, `150`, `40`, `425`, `21`, `177.2600` y los dígitos de códigos de producto) existe en las salidas de herramientas, elimina cualquier URL, carga avisos solo de las páginas citadas y genera enlaces `/files/` y `/pages/`. |
| Salida en la interfaz web | Renderiza la respuesta JSON en el navegador. | Muestra la insignia verde esmeralda **Verified**, las 3 bandas con `°F` sin convertir, una tabla de 9 registros verificados, 3 botones de PDF y vista previa de página, y la traza desplegable de llamadas a herramientas. |

### Resultados del piloto interno privado (anonimizados)

Las cifras medidas siguientes provienen de un piloto interno privado de 50 páginas (43 PDF técnicos) construido para una empresa industrial anónima fabricante y distribuidora de componentes técnicos, evaluado frente a claves bloqueadas y verificadas por personas. Este repositorio público contiene cero archivos privados y funciona con datos 100% sintéticos de NovaSeal Industrial.

| Métrica | Línea base anterior de dos llamadas | Arquitectura de herramientas en varias rondas |
| --- | --- | --- |
| Conjunto de regresión bloqueado (Q01 a Q30) | 28 de 30 correctas | 28 de 30 correctas |
| Nuevos escenarios de negocio (B01 a B11) | No soportado | 11 de 11 correctas |
| Precisión combinada | 28 de 30 (solo regresión) | 39 de 41 correctas |
| Fugas de documentos restringidos | 0 | 0 |
| URLs sin procesar en el texto de respuesta | 0 | 0 |
| Latencia mediana por pregunta | 3.4 s | 5.0 s |
| Coste medio por pregunta | $0.0028 | $0.0048 |

Los 2 fallos en Q01 a Q30 vinieron de límites externos. Un fallo fue un bloqueo del filtro de contenido del proveedor ante una trampa de inyección de instrucciones. El segundo fallo fue un par de números escritos a mano que el extractor previo no capturó.

Los 11 escenarios nuevos (B01 a B11) probaron filtros por cliente, dimensiones, reutilización de planos, filtros con varias condiciones, comparaciones, conteos y errores tipográficos. El gasto total de evaluación fue de $0.2032 bajo un tope de $0.50. El gasto de la prueba en vivo de la interfaz fue de $0.0501 bajo un tope de $0.15.

### Rol y atribución

Arquitectura, modelo de permisos, reglas de calidad de datos, escenarios de evaluación y pruebas en vivo por Leonardo; implementado con herramientas de programación con IA generativa.

## Parte 2. Arquitectura técnica para gerentes de ingeniería y desarrolladores

Esta sección documenta el pipeline de indexación, el ciclo en vivo de peticiones, el esquema SQLite, las fronteras de seguridad, las 5 herramientas de solo lectura, las invariantes de verificación y los compromisos de ingeniería.

### Diagramas de arquitectura

#### Pipeline offline de extracción e indexación con SQLite FTS5

```mermaid
flowchart TD
    Cfg["corpus_config.json (roles, curación, rutas)"] --> Loader["rag_demo/corpus.py load_corpus()"]
    Sel["selection.json (páginas, PDFs, vistas PNG)"] --> Loader
    Ext["Archivos JSON del extractor (results/extractor/run1/*.json)"] --> Loader
    Loader --> Norm["normalize(), code_key(), parse_dates()"]
    Norm --> Flags["static_flags() y older_version() por rol"]
    Flags --> Build["rag_demo/store.py build_database()"]
    Build --> Tmp["Escribe demo.sqlite.tmp (tablas base, visible, warnings, FTS5)"]
    Tmp --> Swap["Reemplazo atómico os.replace() a data/demo.sqlite"]
    Swap --> Store["Store abierto en solo lectura vía URI SQLite (?mode=ro)"]
```

#### Ciclo en vivo de uso de herramientas y verificación determinista

```mermaid
sequenceDiagram
    participant B as Navegador
    participant W as Servidor HTTP (web.py)
    participant A as Asistente (chat.py)
    participant S as Store (SQLite ?mode=ro)
    participant M as Modelo (Demo o ZDR en vivo)

    B->>W: POST /api/chat (cookie, X-Demo-Token, JSON)
    W->>W: Valida Host, Origin, token CSRF, límite 32 KB y claves JSON permitidas
    W->>A: ask(session_id, conversation_id, question)
    A->>A: Verifica conversation_id y toma copia del historial de 5 turnos
    alt Código numérico de 10 dígitos en la pregunta
        A->>S: visible_item_codes(role, codes)
        S-->>A: Conjunto vacío si falta o está restringido
        A-->>W: status="not_found" (0 llamadas al modelo)
    end
    loop Hasta 5 rondas de herramientas (máximo 6 llamadas por ronda)
        A->>M: step(messages, TOOLS, final=False)
        M-->>A: Llamadas a herramientas o respuesta JSON estructurada
        opt El modelo solicitó herramientas
            A->>S: run_tool() sobre consultas SQLite filtradas por rol
            S-->>A: Filas registradas en un Evidence nuevo
        end
    end
    opt Aún falta la respuesta final estructurada
        A->>M: step(messages, TOOLS, final=True, tool_choice="none")
        M-->>A: JSON estricto según ANSWER_SCHEMA
    end
    A->>A: Verifica record_ids y unverified_numbers(), ejecuta strip_links()
    A->>S: warnings(role, cited_page_ids)
    S-->>A: Avisos solo de páginas citadas
    A->>A: Construye enlaces /files/ y /pages/, revalida conversation_id, actualiza deque(maxlen=5)
    A-->>W: Reply.as_json() verificado (omite Reply.hidden)
    W-->>B: 200 JSON (Cache-Control: no-store, CSP con nonce)
```

### Esquema de base de datos y frontera de permisos

`build_database()` en `rag_demo/store.py` crea siete tablas regulares de SQLite y dos tablas virtuales FTS5 dentro de `data/demo.sqlite`:

- `meta` guarda la etiqueta del corpus, la versión del esquema (`1`) y los totales de documentos, páginas y registros.
- `documents` guarda una fila por PDF fuente (`id`, `file_name`, `pdf_path`, `doc_type`, `restricted`).
- `pages` guarda los metadatos de cada página (`id`, `document_id`, `position`, `physical_page`, `image_path`, `product_code`, `product_title`, `material`, `description`, `identity_note`, `customer`, `seller`). También guarda claves normalizadas de agrupación (`material_key`, `customer_key`, `seller_key`) y punteros a registros de ejemplo (`material_record_id`, `customer_record_id`, `seller_record_id`).
- `records` guarda filas a nivel de documento (`:d1` a `:d4`) y filas de valores extraídos (`:v1` a `:vN`) con `product_code`, `property`, `value`, `unit`, `tolerance`, `conditions`, `status`, `note` y `origin`.
- `page_codes` es una tabla de búsqueda `WITHOUT ROWID` indexada sobre `code_key`. Asocia cada código de producto a nivel de página y de registro (incluidas las páginas de catálogo multi-producto) con una clave alfanumérica en mayúsculas.
- `visible` es una tabla de control de acceso `WITHOUT ROWID` que lista cada par `(role, page_id)` que un rol puede leer.
- `warnings` guarda avisos precalculados por rol (`draft`, `blank_form`, `conflict` y `older_version` filtrado por rol), indexados sobre `(role, page_id, position)`.
- `page_search` y `record_search` son tablas virtuales FTS5 con `tokenize = "unicode61 remove_diacritics 2"`.

Antes de indexar y consultar, `corpus.normalize()` elimina marcas combinadas Unicode mediante descomposición NFKD, convierte el texto a minúsculas, compacta acrónimos con puntos (`F.D.A.` pasa a `fda`) y reemplaza separadores no alfanuméricos por espacios. `store.fts_terms()` entrecomilla cada término de búsqueda en una consulta FTS5 `AND` segura y añade búsqueda de prefijo `*` en términos alfabéticos ASCII de 4 o más letras.

Cuatro capas de seguridad aplican el aislamiento de datos:

1. **Capa de base de datos.** `Store._connect()` abre SQLite mediante una URI de solo lectura (`?mode=ro`). Todas las consultas en `Store` hacen `JOIN` con `visible(role, page_id)` usando SQL parametrizado.
2. **Capa de precheck.** `Assistant._answer()` busca códigos numéricos de 10 dígitos (`(?<!\d)\d{10}(?!\d)`) en cada pregunta antes de llamar a cualquier modelo. Si `store.visible_item_codes(role, item_codes)` devuelve vacío, el asistente responde `status="not_found"` con cero llamadas al modelo. Un código restringido como `8890550099` devuelve exactamente la misma carga que un código inexistente bajo el rol `general`.
3. **Capa de archivos.** `GET /files/<doc_id>.pdf` y `GET /pages/<page_id>.png` validan patrones estrictos de ID hexadecimal y comprueban `visible` frente al rol activo de la sesión en cada petición. Las peticiones sin sesión, inexistentes o restringidas reciben todas respuestas JSON `404` idénticas.
4. **Capa HTTP.** `rag_demo/web.py` escucha solo en la interfaz local `127.0.0.1` y comprueba las cabeceras exactas `Host` y `Origin`. Emite una cookie de sesión `demo_session` con `HttpOnly; SameSite=Strict` y exige una cabecera `X-Demo-Token` por proceso verificada con `secrets.compare_digest`. Ese token bloquea CSRF (*Cross-Site Request Forgery*, un ataque donde otra página web engaña al navegador para enviar peticiones no autorizadas a un servidor local). Cada respuesta incluye `Cache-Control: no-store` y una CSP estricta (*Content Security Policy*, una cabecera del navegador que controla qué scripts, imágenes y conexiones están permitidos). Esa política inyecta un nonce de script por proceso y fija `default-src 'none'`, `frame-ancestors 'none'`, `base-uri 'none'` y `form-action 'none'`. Los manejadores `POST` aceptan solo listas blancas exactas de claves JSON (`{"role"}` en `/api/role` y `{"conversation_id", "question"}` en `/api/chat`), por lo que cualquier campo `history` o `role` enviado por el cliente en `/api/chat` falla al instante. Los cuerpos de petición tienen un límite de 32 KB (`32768` bytes), las preguntas tienen un límite de `2000` caracteres, se rechazan `Transfer-Encoding` y constantes JSON no estándar (`NaN`, `Infinity`), y `log_message` no escribe nada para evitar que las consultas lleguen a los registros del servidor.

### Las 5 herramientas de solo lectura

Cada herramienta se declara en `rag_demo/tools.py` con validación estricta de esquema JSON (`additionalProperties: false`). Los argumentos inválidos devuelven un JSON estructurado `{"error": ...}` al modelo en lugar de romper el turno.

| Herramienta | Entradas | Propósito | Restricciones de seguridad |
| --- | --- | --- | --- |
| `search_pages` | `text`, `customer`, `seller`, `material`, `code`, `doc_type`, `limit` (1 a 25, por defecto 10) | Localizar páginas visibles para el rol con palabras clave FTS5, códigos numéricos exactos o alfanuméricos parciales, filtros de metadatos o tipo de documento. | Exige al menos un filtro buscable. Los códigos solo numéricos deben coincidir exactamente en `page_codes`. Hace `JOIN` con `visible`, recorta descripciones a 200 caracteres y devuelve solo los nombres de tipo de aviso. |
| `search_values` | `property`, `value`, `page_ids` (1 a 50), `doc_type`, `limit` (1 a 50, por defecto 20) | Buscar registros de propiedades y valores técnicos en páginas visibles, con filtro opcional por `page_ids` candidatos o `doc_type`. | Exige `property` o `value` buscable. Hace `JOIN` con `visible` en cada fila y limita la salida a 50 registros. |
| `get_page_records` | `page_ids` (obligatorio, 1 a 5), `properties` (opcional, 1 a 10) | Leer metadatos completos de página, avisos filtrados por rol y registros extraídos para páginas concretas, conservando solo propiedades coincidentes junto a los registros de identidad del documento cuando se indica `properties`. | Tope duro de 5 páginas por llamada y `MAX_RECORDS_PER_READ = 120` registros en total. Hace `JOIN` con `visible` y reporta de forma idéntica los IDs inexistentes o restringidos en `not_found`. |
| `suggest_similar` | `text` (obligatorio), `field` (`code`, `material`, `title`, `customer`, `seller`, `property`, `any`, por defecto `any`) | Sugerir coincidencias ortográficas cercanas del vocabulario visible para el rol cuando una búsqueda exacta devuelve cero resultados. | Rechaza consultas con 6 o más dígitos seguidos (`LONG_DIGITS`) y omite códigos solo numéricos. Exige similitud mínima de `0.75`, con tope de 5 sugerencias y 3 `page_id` por sugerencia. |
| `count_summary` | `group_by` (obligatorio: `material`, `customer`, `seller`, `doc_type`), `top` (1 a 20, por defecto 20) | Devolver conteos exactos de documentos y páginas con SQL `GROUP BY` para variantes escritas sin aritmética del LLM. | Traduce `group_by` con una lista blanca fija (`_GROUP_SPECS`) sin columnas SQL dinámicas. Hace `JOIN` con `visible`, mantiene separadas las variantes escritas y devuelve hasta 3 `example_record_ids` por grupo. |

### Invariantes de verificación determinista y memoria

`Assistant` en `rag_demo/chat.py` aplica cinco invariantes en cada turno:

- **Objeto `Evidence` nuevo por turno.** Cada llamada a `Assistant._answer()` crea un objeto `Evidence` vacío. `tools.walk()` recopila texto y valores numéricos de las respuestas de herramientas en `Evidence.facts`. Omite de forma explícita `ID_FIELDS` (`page_id`, `record_id`, `page_ids`, `record_ids`, `example_record_ids`, `document_id`) para que los dígitos dentro de identificadores internos nunca validen mediciones inventadas.
- **Validación estricta de `record_ids` y números.** Cada ID en la lista `record_ids` del modelo debe existir en el `Evidence.records` de este turno. `unverified_numbers()` extrae cada token numérico del texto limpio y normaliza comas y ceros finales con `Decimal`. Quita IDs conocidos, marcadores de lista, números físicos de página válidos y conteos acotados de resultados, y luego contrasta cada número restante con `Evidence.facts`, los conteos citados y las preguntas del usuario. Si falla cualquier ID o número, `Assistant._unverified()` asigna `status="unverified"` y guarda el texto rechazado en `Reply.hidden`, que `Reply.as_json()` omite. El usuario ve entonces un mensaje fijo seguro más hasta 60 registros recuperados directamente (`UNVERIFIED_RECORDS`).
- **Asimetría de memoria.** Las preguntas anteriores del usuario en la ventana de 5 turnos se unen en `asked`, de modo que el asistente puede repetir restricciones numéricas dichas por el usuario (como una temperatura o un diámetro objetivo). Los números e IDs de registro que aparecieron solo en respuestas anteriores del asistente quedan fuera de `asked` y de `Evidence.records`. En turnos de seguimiento, el modelo debe volver a llamar a las herramientas para citar cualquier especificación.
- **Avisos solo de páginas citadas y enlaces generados por Python.** `strip_links()` elimina `http://`, `https://`, `www.` y tokens con forma de ruta del texto del modelo. `_warnings()` consulta avisos únicamente para los `page_id` únicos presentes en los registros mostrados. De ese modo, las páginas vistas en búsquedas sin citar nunca añaden alertas ajenas. `_sources()` y `_format_records()` construyen en Python los enlaces `/files/<document_id>.pdf#page=<physical_page>` y `/pages/<page_id>.png`.
- **Ventana deslizante de 5 turnos en RAM del servidor.** Las sesiones viven en RAM (memoria temporal que se borra al cerrar el proceso) dentro de un `OrderedDict` con desalojo LRU limitado a `MAX_SESSIONS = 20`. Cada `Session` guarda `role`, `conversation_id` y una cola `deque(maxlen=5)` de pares verificados `(question, answer)` en texto plano. El JSON bruto de herramientas y el historial enviado por el cliente nunca entran en memoria. Cambiar de rol o pulsar **New conversation** ejecuta `switch_role()`, que borra `session.history` y rota `conversation_id`. Cualquier petición en curso que termine después de una rotación detecta el desajuste bajo `self._lock` y devuelve `status="discarded"`. Los turnos con estado `discarded`, `unverified`, `out_of_scope`, rechazos del precheck o errores del modelo nunca se guardan en el historial.

### Compromisos de ingeniería

| Decisión | Alternativas consideradas | Por qué se eligió | Limitaciones y siguiente paso a 500+ documentos |
| --- | --- | --- | --- |
| Un solo extractor visual potente | Verificación cruzada con dos modelos visuales distintos | Reduce a la mitad el coste y la latencia de extracción y mantiene un único esquema JSON por página. Las comprobaciones deterministas de conflictos y números frenan errores de redacción después. | Las anotaciones a mano o escaneos tenues que omita ese extractor no entran en SQLite. A 500+ documentos, añadir una segunda pasada selectiva o una cola de revisión humana para páginas manuscritas o de baja confianza. |
| SQLite, FTS5 y 5 herramientas de solo lectura | Base de datos NoSQL, búsqueda vectorial pura o SQL generado por IA | Los `JOIN` relacionales aplican la visibilidad por rol y la coincidencia exacta de códigos numéricos, FTS5 ofrece búsqueda rápida por palabra y prefijo en un solo archivo local, y `count_summary` devuelve totales exactos con SQL `GROUP BY` sin aritmética del LLM ni riesgo de inyección SQL. | La búsqueda por palabra y prefijo puede perder paráfrasis técnicas sin palabras compartidas con la ficha. A 500+ documentos, mantener SQLite como fuente de verdad y añadir una pequeña tabla de sinónimos del dominio o recuperación híbrida por embeddings como entrada a las mismas herramientas verificadas. |
| Biblioteca estándar de Python puro | LangChain u otros frameworks de orquestación | Cero dependencias en tiempo de ejecución en `pyproject.toml`, control total sobre cabeceras de seguridad HTTP, esquemas JSON estrictos y verificación determinista en 8 módulos núcleo (4,270 líneas, más 1,070 líneas para el modelo demo offline con guion). | Los reintentos propios, el streaming de respuestas y la telemetría deben escribirse a medida cuando hagan falta. A 500+ documentos en producción multi-equipo, mantener el núcleo de verificación en Python puro y colocar delante un servidor ASGI estándar o un proxy inverso. |
| Ventana deslizante de 5 turnos en RAM (`deque(maxlen=5)`) | Memoria resumida por IA o historial persistente en base de datos | Presupuesto de tokens predecible, cero deriva por resúmenes generados, borrado instantáneo al cambiar de rol y cero consultas sensibles escritas en disco. | Reiniciar el proceso borra las sesiones activas y la memoria no se comparte entre varios procesos de servidor. A 500+ documentos con varios procesos de servidor, mover el estado de sesión a un Redis cifrado con expiración automática (TTL) indexado por rol y `conversation_id`. |
| Zero Data Retention (ZDR) estricto y reserva de coste en el peor caso | Enrutamiento estándar de API o alertas de facturación posteriores | `OpenRouterZDRModel.connect()` verifica los listados ZDR de proveedores y rechaza endpoints con `safety_retention` activo. `SpendLedger.reserve()` bloquea el coste en el peor caso antes de cada llamada de red para que peticiones simultáneas no superen el presupuesto. | Restringe los proveedores y modelos disponibles a endpoints ZDR verificados, y la reserva en el peor caso puede rechazar una petición cerca del tope aunque el coste real fuera menor. A 500+ documentos, combinar acuerdos ZDR empresariales con libros de gasto por equipo y reinicios automáticos de presupuesto. |

### Inicio rápido

El modo demo offline necesita Python 3.11 o superior y cero paquetes de terceros. No hace falta ninguna clave de API.

1. Construye el índice local SQLite FTS5 a partir del corpus sintético NovaSeal:

```bash
python3 -m rag_demo build
```

Salida esperada:

```text
Built data/demo.sqlite (15 documents, 16 pages, 155 records; general=13, engineering=16).
```

2. Inicia el servidor web local en modo demo offline:

```bash
python3 -m rag_demo serve
```

Salida esperada:

```text
Serving NovaSeal Industrial Technical Corpus with model 'demo/scripted-tool-caller' at http://127.0.0.1:8768
```

3. Abre `http://127.0.0.1:8768/` en tu navegador local.

#### Modo opcional en vivo con retención cero de datos (ZDR)

Zero Data Retention (ZDR) garantiza que el proveedor del modelo no retiene tus consultas ni respuestas para registros o entrenamiento.

Ejecuta con enrutamiento OpenRouter ZDR (`openrouter-gpt` u `openrouter-claude`, con tope por defecto de `$0.15`):

```bash
OPENROUTER_API_KEY=your-openrouter-key python3 -m rag_demo serve --mode openrouter --profile openrouter-gpt --limit 0.15
```

Ejecuta contra un endpoint directo compatible con OpenAI (usa `gpt-4.1-mini` y `https://api.openai.com/v1` por defecto, configurables con `OPENAI_MODEL` y `OPENAI_BASE_URL`):

```bash
OPENAI_API_KEY=your-openai-key python3 -m rag_demo serve --mode openai --limit 0.15
```

#### Cómo regenerar el corpus sintético, las capturas y las pruebas

Instala las dependencias de desarrollo (`pytest`, `ruff` y `Pillow` para generar los PDF y PNG sintéticos):

```bash
pip install pytest ruff Pillow
```

Regenera el conjunto sintético NovaSeal (15 documentos, 16 páginas y 155 registros extraídos) y reconstruye el índice:

```bash
python3 scripts/generate_corpus.py
python3 -m rag_demo build
```

Regenera las 4 capturas Retina de la interfaz en `docs/images/` (usa la biblioteca estándar de Python más un binario local de Chromium en `/usr/bin/chromium`, ajustable con `--chromium`):

```bash
python3 scripts/capture_screenshots.py
```

Ejecuta la suite completa de verificación (112 pruebas `pytest`, revisión `ruff`, comprobación de formato `ruff` y escáner de privacidad):

```bash
pytest -q
ruff check rag_demo scripts tests
ruff format --check rag_demo scripts tests
python3 scripts/privacy_check.py
```

### Estructura del repositorio

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                  # Matriz CI (Python 3.11 y 3.12): ruff, build, pytest y privacy check
├── data/
│   └── novaseal/
│       ├── corpus_config.json      # Restricciones por rol y notas de curación
│       ├── selection.json          # Manifiesto de páginas que enlaza PDFs, PNGs y extracciones
│       ├── pdfs/ready/             # 15 PDFs sintéticos de NovaSeal agrupados por tipo de documento
│       ├── renders/                # 16 vistas previas PNG renderizadas por página
│       └── results/extractor/run1/ # 16 archivos JSON extraídos por página (155 registros en total)
├── docs/
│   └── images/                     # 4 capturas Retina en vivo incrustadas en este README
├── rag_demo/
│   ├── __init__.py
│   ├── __main__.py                 # Punto de entrada CLI: subcomandos build y serve
│   ├── chat.py                     # Ciclo de herramientas en rondas, verificación determinista y memoria de 5 turnos
│   ├── corpus.py                   # Normalización, fechas y avisos estáticos y filtrados por rol
│   ├── demo_model.py               # Modelo offline con guion para flujos de demostración deterministas
│   ├── index.html                  # Interfaz web en un solo archivo (CSP con nonce, cabecera CSRF, traza desplegable)
│   ├── model.py                    # Adaptadores OpenRouter ZDR y OpenAI más reserva SpendLedger
│   ├── store.py                    # Constructor atómico SQLite FTS5 y Store de solo lectura por rol
│   ├── tools.py                    # 5 herramientas declarativas de solo lectura, esquemas JSON estrictos y Evidence
│   └── web.py                      # Servidor HTTP endurecido en 127.0.0.1 (CSRF, CSP, listas blancas y archivos)
├── scripts/
│   ├── capture_screenshots.py      # Generador de capturas con Chromium headless CDP y verificador de enlaces
│   ├── generate_corpus.py          # Generador determinista de PDFs, PNGs y JSON sintéticos de NovaSeal
│   └── privacy_check.py            # Escáner de privacidad y secretos sin dependencias externas
├── tests/
│   ├── conftest.py                 # Fixtures compartidos de base de datos sintética
│   ├── test_chat_and_model.py      # Pruebas de verificación determinista, memoria, ZDR y presupuesto
│   ├── test_http.py                # Pruebas de loopback, Host, Origin, CSRF, CSP, listas blancas y archivos
│   ├── test_store.py               # Pruebas de normalización, búsqueda FTS5, avisos y aislamiento de roles
│   └── test_tools.py               # Pruebas de esquemas estrictos, recorrido Evidence y límites de herramientas
├── LICENSE                         # Licencia MIT
├── pyproject.toml                  # Cero dependencias de ejecución; herramientas dev opcionales y config ruff/pytest
├── README.en.md                    # Documentación en inglés
└── README.md                       # Documentación principal en español
```

### Licencia

Este repositorio se publica bajo la licencia MIT. Consulta [LICENSE](LICENSE) para ver los términos completos.
