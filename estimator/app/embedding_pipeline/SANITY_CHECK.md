> Registro histórico: `scripts/compare.py` se sustituyó por `scripts/query_examples.py`; los comandos de abajo ya no se pueden ejecutar tal cual.

# Pareja A - Textos semánticamente cercanos

uv run python scripts/compare.py "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app" "Authorization service using JSON Web Tokens for a banking application"

Text A: OAuth 2.0 authentication backend with JWT tokens for fintech mobile app
Text B: Authorization service using JSON Web Tokens for a banking application
Cosine Similarity: 0.5957

# Pareja B - Textos no relacionados
uv run python scripts/compare.py "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app" "Database migration from MySQL to PostgreSQL with zero downtime"

Text A: OAuth 2.0 authentication backend with JWT tokens for fintech mobile app
Text B: Database migration from MySQL to PostgreSQL with zero downtime
Cosine Similarity: 0.1920

# Pareja C - Textos genéricos y ambiguos
uv run python scripts/compare.py "Backend services" "API development"

Text A: Backend services
Text B: API development
Cosine Similarity: 0.5407

Los resultados obtenidos están dentro de lo esperado ya que para el primer caso donde ambos textos apuntan a un servicio de autenticación mediante JWT la similitud coseno está en el orden de 0.6, que es similar a la similitud del tercer caso donde ambos hablan sobre desarrollos de backend pero con menos especificidad.
Para el segundo caso, la similitu es muy baja tal como se esperaba ya que un texto apunta a un sistema de autenticación con JWT y el otro a una migración de base de datos.
