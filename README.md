# Detecta Leopardo

Sistema full-stack de **detecção** e **reidentificação (Re-ID) individual de leopardos** utilizando visão computacional, embeddings visuais e busca vetorial com PostgreSQL + `pgvector`.

Projeto desenvolvido durante a disciplina de Inteligência Artificial.

---

## Sumário

- [Visão Geral](#visão-geral)
- [Funcionalidades](#funcionalidades)
- [Arquitetura do Sistema](#arquitetura-do-sistema)
- [Como Funciona o Pipeline de IA](#como-funciona-o-pipeline-de-ia)
  - [1. Detecção Zero-Shot (Grounding DINO)](#1-detecção-zero-shot-grounding-dino)
  - [2. Extração de Embeddings Visuais (MegaDescriptor)](#2-extração-de-embeddings-visuais-megadescriptor)
  - [3. Fluxo de Cadastro de Indivíduos](#3-fluxo-de-cadastro-de-indivíduos)
  - [4. Fluxo de Detecção e Reidentificação (Re-ID)](#4-fluxo-de-detecção-e-reidentificação-re-id)
- [Stack Tecnológica](#stack-tecnológica)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Modelagem do Banco de Dados](#modelagem-do-banco-de-dados)
- [Referência da API](#referência-da-api)
- [Interface Web (Frontend)](#interface-web-frontend)
- [Como Executar Localmente](#como-executar-localmente)
- [Testes Automatizados](#testes-automatizados)
- [Licença](#licença)

---

## Visão Geral

O **Detecta Leopardo** permite catalogar indivíduos de leopardos (*Panthera pardus* e subespécies) a partir de fotografias e, posteriormente, identificar automaticamente quais indivíduos cadastrados aparecem em novas imagens — mesmo quando há múltiplos animais na mesma foto.

O sistema combina dois modelos especializados de Inteligência Artificial:
1. **Grounding DINO** para localizar todos os leopardos presentes na imagem via detecção *zero-shot* guiada por texto (`"leopard"`).
2. **MegaDescriptor-T-224** para extrair uma assinatura visual (*embedding* de 768 dimensões normalizado em L2) do recorte de cada animal, capturando padrões únicos da pelagem/rosetas.

Esses embeddings são armazenados no **PostgreSQL com a extensão `pgvector`**, permitindo consultas rápidas de similaridade por distância de cosseno para reidentificar cada indivíduo.

---

## Funcionalidades

- **Detecção e Reidentificação (`/detect`)**:
  - Upload de imagens com pré-visualização imediata.
  - Detecção de um ou múltiplos leopardos na mesma imagem.
  - Desenho responsivo das *bounding boxes* e rótulos sobre a imagem via HTML5 Canvas (`DetectionCanvas`), diferenciando indivíduos identificados (verde) e desconhecidos (âmbar).
  - Ajuste dinâmico do limiar mínimo de similaridade Re-ID (30% a 95%, padrão 65%).
  - Exibição dos candidatos mais próximos (*Top-K*) com miniatura de referência e barra de similaridade.
- **Cadastro de Indivíduos (`/add`)**:
  - Formulário com código único, nome opcional, espécie (padrão `Panthera pardus`) e upload de imagem (clique ou *drag-and-drop*).
  - Validação automática garantindo que a imagem contenha **exatamente 1 leopardo** antes de gerar o recorte e o embedding.
  - Persistência atômica entre banco de dados e disco (com limpeza automática do arquivo salvo em caso de falha/rollback).
- **Adição de Múltiplas Fotos por Indivíduo (API)**:
  - Endpoint `POST /leopard/{code}/images` para associar novas fotografias e embeddings a um leopardo já existente, aumentando a robustez da reidentificação em diferentes ângulos e iluminações.
- **Catálogo de Leopardos (`/list`)**:
  - Listagem paginada (12 registros por página) ordenada por data de cadastro.
  - Busca *case-insensitive* por código, nome ou espécie.
  - Exibição da foto recortada mais recente servida diretamente pelo backend (`/storage`), contagem de fotos e data de registro.

---

## Arquitetura do Sistema

```mermaid
flowchart LR
    User["Usuário (Navegador)"] --> FE["Frontend Next.js (App Router)<br/>http://localhost:3000"]

    FE -->|"REST API (JSON / multipart)<br/>& imagens /storage"| API["Backend FastAPI<br/>http://localhost:8000"]

    subgraph Pipeline["Pipeline de IA (PyTorch)"]
        GD["Grounding DINO<br/>(IDEA-Research/grounding-dino-tiny)<br/>Detecção Zero-Shot"]
        Crop["Pré-processamento PIL<br/>EXIF + Recorte da Bounding Box"]
        MD["MegaDescriptor-T-224<br/>(timm / Hugging Face)<br/>Embedding 768d L2-normalizado"]
        GD --> Crop --> MD
    end

    API --> Pipeline
    API -->|"SQLAlchemy + pgvector<br/>Distância de Cosseno (<=>)"| DB[("PostgreSQL 16 + pgvector<br/>leopards / leopard_images / embeddings")]
    API -->|"Recortes JPEG (q=95)"| FS["Storage Local<br/>backend/storage/leopards/"]
```

---

## Como Funciona o Pipeline de IA

### 1. Detecção Zero-Shot (Grounding DINO)

Implementada em `backend/app/detection/grounding_dino.py` (`GroundingDinoDetector`):

- **Modelo padrão**: `IDEA-Research/grounding-dino-tiny` (sobrescrevível pela variável de ambiente `GROUNDING_DINO_MODEL_ID`).
- **Prompt textual**: `("leopard",)`.
- **Thresholds padrão**:
  - `box_threshold = 0.35` (confiança mínima da caixa delimitadora).
  - `text_threshold = 0.25` (confiança mínima da associação ao rótulo textual).
- **Carregamento preguiçoso (*lazy loading*) thread-safe**: o modelo e o processador são carregados apenas na primeira inferência, protegidos por `threading.Lock`, com seleção automática entre `cuda` (GPU) e `cpu`.
- **Suporte a modo offline**: respeita a variável `HF_HUB_OFFLINE` (`1`, `true` ou `yes`) para carregar exclusivamente do cache local do Hugging Face.
- **Saída**: lista de detecções ordenadas por `confidence` decrescente, contendo `class_id`, `class_name`, `confidence` e `bounding_box` (`x1`, `y1`, `x2`, `y2`).

### 2. Extração de Embeddings Visuais (MegaDescriptor)

Implementada em `backend/app/reid/megadescriptor.py` (`MegaDescriptorExtractor`):

- **Modelo**: `hf-hub:BVRA/MegaDescriptor-T-224` carregado via `timm.create_model(..., pretrained=True, num_classes=0)`.
- **Transformações**: resolvidas automaticamente a partir da configuração do modelo (`resolve_model_data_config` + `create_transform(..., is_training=False)`).
- **Saída**: vetor denso de **768 dimensões** normalizado pela norma L2 (`torch.nn.functional.normalize(embedding, p=2, dim=1)`), garantindo que a similaridade de cosseno opere sobre vetores unitários.
- Também utiliza *lazy loading* thread-safe e seleção automática de GPU/CPU.

### 3. Fluxo de Cadastro de Indivíduos

Executado por `LeopardService.register_leopard` (`POST /leopard/register`) e `LeopardService.add_leopard_image` (`POST /leopard/{code}/images`):

1. **Validação de entrada**: verifica `Content-Type` (`image/*`), arquivo não vazio, normalização do código (máx. 50 chars), nome (máx. 100 chars), espécie (máx. 100 chars, padrão `"Panthera pardus"`) e unicidade do `code` (ou existência no caso de adicionar foto).
2. **Decodificação de imagem**: corrige orientação EXIF (`ImageOps.exif_transpose`) e converte para RGB.
3. **Detecção estrita de indivíduo único**: executa o Grounding DINO e exige **exatamente 1 detecção** (retorna HTTP `400` se detectar 0 ou mais de 1 leopardo, evitando ambiguidade ao associar o embedding ao indivíduo).
4. **Recorte e Embedding**: recorta a *bounding box* (com *clamp* seguro nos limites da imagem), extrai o vetor de 768 dimensões com o MegaDescriptor e valida sua dimensionalidade contra `EMBEDDING_DIMENSION`.
5. **Persistência atômica**:
   - Salva o recorte em `backend/storage/leopards/<leopard_id>/<image_id>.jpg` (JPEG qualidade 95).
   - Insere `Leopard` (se novo), `LeopardImage` e `Embedding` em uma única transação SQLAlchemy.
   - Em caso de qualquer erro no `commit` (ex.: `IntegrityError` por corrida de código duplicado), executa `db.rollback()` e remove automaticamente o arquivo salvo (e o diretório se ficar vazio).

### 4. Fluxo de Detecção e Reidentificação (Re-ID)

Executado por `LeopardService.detect` (`POST /leopard/detect`):

1. **Decodificação e Detecção**: decodifica a imagem (com correção EXIF) e detecta **todos** os leopardos presentes com Grounding DINO.
2. **Re-ID por detecção**: para cada *bounding box* encontrada:
   - Recorta a região do animal e gera seu embedding L2-normalizado (768d) via MegaDescriptor.
   - Consulta o PostgreSQL filtrando embeddings compatíveis com o mesmo `model_name` e `model_version` do extrator atual.
   - Ordena os registros pela **distância de cosseno** (`Embedding.vector.cosine_distance(vector)`, operador `<=>` do `pgvector`), buscando `max(top_k * 5, 20)` linhas mais próximas.
   - **Deduplicação por indivíduo**: como um mesmo leopardo pode possuir várias imagens cadastradas, o serviço percorre os resultados ordenados mantendo apenas a **melhor correspondência** (menor distância) de cada `leopard_id`, até completar `top_k` candidatos distintos.
   - Converte distância em similaridade: $\text{similarity} = \text{clamp}(1.0 - \text{distance},\ 0.0,\ 1.0)$.
   - Classifica como `matched = true` se a maior similaridade for $\ge \text{threshold}$ (padrão `0.65`), retornando o leopardo identificado, o caminho da foto de referência mais parecida e a lista completa de candidatos *Top-K*.

---

## Stack Tecnológica

| Camada | Tecnologias |
| :--- | :--- |
| **Backend** | Python 3.14, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, Alembic, `python-dotenv`, `python-multipart` |
| **IA / Visão Computacional** | PyTorch, Hugging Face `transformers` (`Grounding DINO`), `timm` (`MegaDescriptor-T-224`), Pillow (PIL) |
| **Banco de Dados** | PostgreSQL 16 + extensão `pgvector` (via Docker Compose), `psycopg` (v3) |
| **Frontend** | Next.js 16 (App Router, Turbopack, React Compiler), React 19, TypeScript 5, Tailwind CSS v4, `lucide-react` |
| **Testes** | Pytest (testes unitários com dublês e teste de integração do pipeline real) |

---

## Estrutura do Projeto

```text
detecta-leopardo/
├── LICENSE
├── README.md
├── backend/
│   ├── .env                         # Variáveis de ambiente do backend (DATABASE_URL, EMBEDDING_DIMENSION)
│   ├── alembic.ini                  # Configuração do Alembic
│   ├── docker-compose.yml           # Container PostgreSQL 16 + pgvector
│   ├── migrations/
│   │   ├── env.py                   # Integração do Alembic com SQLAlchemy e .env
│   │   └── versions/
│   │       └── 6767c8c15c56_create_initial_tables.py
│   ├── app/
│   │   ├── main.py                  # Instância FastAPI, CORS e mount de /storage
│   │   ├── database/
│   │   │   └── connection.py        # Engine SQLAlchemy, SessionLocal, Base e get_db
│   │   ├── detection/
│   │   │   └── grounding_dino.py    # Detector zero-shot Grounding DINO
│   │   ├── reid/
│   │   │   └── megadescriptor.py    # Extrator de embeddings MegaDescriptor-T-224
│   │   ├── models/
│   │   │   └── entities.py          # Entidades ORM: Leopard, LeopardImage, Embedding
│   │   ├── schemas/
│   │   │   └── leopard_schema.py    # Schemas Pydantic de resposta da API
│   │   ├── services/
│   │   │   └── leopard_service.py   # Regras de negócio (detecção, Re-ID, cadastro, listagem)
│   │   ├── routes/
│   │   │   └── leopard_router.py    # Endpoints REST sob o prefixo /leopard
│   │   ├── utils/
│   │   │   └── load_image.py        # Decodificação EXIF, recorte, salvamento e rollback de arquivos
│   │   └── images/
│   │       └── leopardo.png         # Imagem de exemplo usada no teste de integração
│   ├── storage/
│   │   └── leopards/                # Recortes salvos em <leopard_id>/<image_id>.jpg
│   └── tests/
│       ├── test_grounding_dino_detector.py
│       ├── test_leopard_listing.py
│       ├── test_leopard_registration.py
│       └── test_leopard_reid.py
└── frontend/
    ├── .env                         # NEXT_PUBLIC_API_URL
    ├── next.config.ts               # Configuração Next.js (Turbopack, React Compiler)
    ├── package.json
    └── src/
        ├── app/
        │   ├── layout.tsx           # Layout global (fontes Geist, Header e Footer)
        │   ├── globals.css          # Tema Tailwind v4 (--primary: #592e02)
        │   ├── page.tsx             # Página inicial (/)
        │   ├── detect/page.tsx      # Página de detecção e Re-ID (/detect)
        │   ├── add/page.tsx         # Página de cadastro de leopardo (/add)
        │   └── list/page.tsx        # Página de listagem/catálogo (/list)
        ├── components/
        │   ├── detection/
        │   │   └── detectionCanvas.tsx  # Overlay Canvas responsivo para bounding boxes e rótulos
        │   ├── header/header.tsx        # Barra de navegação superior
        │   └── footer/footer.tsx        # Rodapé
        ├── models/
        │   ├── BoundingBox.tsx
        │   ├── Detection.tsx
        │   └── Leopard.ts
        └── services/
            ├── detect_leopard.tsx   # Cliente HTTP para POST /leopard/detect
            ├── register_leopard.ts  # Cliente HTTP para POST /leopard/register
            └── list_leopards.ts     # Cliente HTTP para GET /leopard e montagem de URLs de imagem
```

---

## Modelagem do Banco de Dados

O banco relacional/vetorial é composto por três tabelas versionadas via Alembic (`backend/migrations/versions/6767c8c15c56_create_initial_tables.py`):

```mermaid
erDiagram
    leopards ||--o{ leopard_images : "possui (1:N, cascade delete)"
    leopard_images ||--o{ embeddings : "gera (1:N, cascade delete)"

    leopards {
        uuid id PK
        varchar(50) code UK "Código identificador único"
        varchar(100) name "Nome opcional"
        varchar(100) species "Padrão: Panthera pardus"
        timestamptz created_at
    }

    leopard_images {
        uuid id PK
        uuid leopard_id FK
        varchar(500) image_path "Caminho relativo POSIX (storage/leopards/...)"
        timestamptz created_at
    }

    embeddings {
        uuid id PK
        uuid image_id FK
        varchar(100) model_name "Ex: BVRA/MegaDescriptor-T-224"
        varchar(100) model_version "Ex: T-224"
        vector(768) vector "Vetor pgvector L2-normalizado"
        timestamptz created_at
    }
```

**Destaques do esquema:**
- A tabela `embeddings` possui restrição de unicidade composta `UNIQUE (image_id, model_name, model_version)`, permitindo coexistência segura de múltiplos modelos/versões de Re-ID sem reescrever embeddings anteriores.
- A coluna `vector` utiliza `pgvector.sqlalchemy.Vector(EMBEDDING_DIMENSION)` (768 dimensões para o `MegaDescriptor-T-224`).

---

## Referência da API

Base URL padrão em desenvolvimento: `http://localhost:8000`  
Documentação interativa (Swagger UI): `http://localhost:8000/docs`

### 1. Listar Leopardos
`GET /leopard`

Retorna os leopardos cadastrados ordenados por `created_at DESC, code ASC`, acompanhados de suas imagens (ordenadas da mais recente para a mais antiga).

- **Query params**:
  - `search` *(string, opcional, máx. 100)*: filtra por `code`, `name` ou `species` (`ILIKE`).
  - `limit` *(int, padrão `50`, intervalo `1..200`)*.
  - `offset` *(int, padrão `0`, mínimo `0`)*.
- **Resposta `200 OK`**:
```json
{
  "total": 1,
  "items": [
    {
      "id": "06d240dd-f589-40c7-b953-cdcb6390d93c",
      "code": "LEO-001",
      "name": "Manchas",
      "species": "Panthera pardus",
      "created_at": "2026-12-01T15:00:00Z",
      "image_count": 1,
      "images": [
        {
          "id": "8bb6f28d-bd6a-4bf6-a311-26143f221fb7",
          "leopard_id": "06d240dd-f589-40c7-b953-cdcb6390d93c",
          "image_path": "storage/leopards/06d240dd-f589-40c7-b953-cdcb6390d93c/8bb6f28d-bd6a-4bf6-a311-26143f221fb7.jpg",
          "created_at": "2026-12-01T15:00:00Z"
        }
      ]
    }
  ]
}
```

---

### 2. Detectar e Reidentificar Leopardos
`POST /leopard/detect`

Detecta todos os leopardos presentes na imagem enviada e executa a busca vetorial de Re-ID para cada detecção.

- **Body (`multipart/form-data`)**:
  - `image` *(arquivo, obrigatório)*: imagem válida (`image/*`).
- **Query params**:
  - `threshold` *(float, padrão `0.65`, intervalo `0.0..1.0`)*: limiar mínimo de similaridade para considerar um indivíduo identificado.
  - `top_k` *(int, padrão `3`, intervalo `1..10`)*: número máximo de indivíduos candidatos retornados por detecção.
- **Resposta `200 OK`**:
```json
{
  "filename": "leopardo.png",
  "detections": [
    {
      "class_id": 0,
      "class_name": "leopard",
      "confidence": 0.91,
      "bounding_box": {
        "x1": 120.5,
        "y1": 45.2,
        "x2": 480.0,
        "y2": 390.8
      },
      "reid": {
        "matched": true,
        "threshold": 0.65,
        "leopard": {
          "id": "06d240dd-f589-40c7-b953-cdcb6390d93c",
          "code": "LEO-001",
          "name": "Manchas",
          "species": "Panthera pardus",
          "created_at": "2026-12-01T15:00:00Z"
        },
        "similarity": 0.942,
        "matched_image_path": "storage/leopards/06d240dd-f589-40c7-b953-cdcb6390d93c/8bb6f28d-bd6a-4bf6-a311-26143f221fb7.jpg",
        "candidates": [
          {
            "leopard": {
              "id": "06d240dd-f589-40c7-b953-cdcb6390d93c",
              "code": "LEO-001",
              "name": "Manchas",
              "species": "Panthera pardus",
              "created_at": "2026-12-01T15:00:00Z"
            },
            "similarity": 0.942,
            "image_path": "storage/leopards/06d240dd-f589-40c7-b953-cdcb6390d93c/8bb6f28d-bd6a-4bf6-a311-26143f221fb7.jpg"
          }
        ]
      }
    }
  ]
}
```
- **Erros comuns**: `400` (arquivo inválido, vazio ou corrompido).

---

### 3. Cadastrar Novo Leopardo
`POST /leopard/register`

Cadastra um novo indivíduo, detecta e recorta o animal na imagem, salva o recorte e persiste o embedding inicial.

- **Body (`multipart/form-data`)**:
  - `code` *(string, obrigatório, máx. 50)*: identificador único do leopardo (ex.: `LEO-001`).
  - `name` *(string, opcional, máx. 100)*: nome do indivíduo.
  - `species` *(string, opcional, máx. 100, padrão `"Panthera pardus"`)*.
  - `image` *(arquivo, obrigatório)*: imagem contendo **apenas 1 leopardo**.
- **Resposta `201 Created`**: retorna os objetos `leopard`, `image`, `embedding` (incluindo `model_name`, `model_version` e `dimension`) e `detection`.
- **Erros comuns**:
  - `400`: arquivo inválido/corrompido, campos inválidos, nenhum leopardo detectado ou múltiplos leopardos detectados.
  - `409 Conflict`: já existe um leopardo com o `code` informado.

---

### 4. Adicionar Nova Imagem a um Leopardo Existente
`POST /leopard/{code}/images`

Adiciona uma nova imagem recortada e seu embedding a um indivíduo já cadastrado.

- **Path param**: `code` *(string)* — código do leopardo cadastrado.
- **Body (`multipart/form-data`)**: `image` *(arquivo, obrigatório)* — imagem contendo **apenas 1 leopardo**.
- **Resposta `201 Created`**: mesmo formato de `POST /leopard/register`.
- **Erros comuns**: `404 Not Found` (código não encontrado), `400` (validação de imagem/detecção).

---

### 5. Arquivos Estáticos
`GET /storage/{path}`

Serve os recortes armazenados em `backend/storage/` (ex.: `/storage/leopards/<leopard_id>/<image_id>.jpg`), consumidos pelo frontend para exibir miniaturas e cards do catálogo.

---

## Interface Web (Frontend)

O frontend em Next.js App Router possui navegação no `Header` para as rotas principais:

- **`/` (`src/app/page.tsx`)**: página inicial da aplicação.
- **`/detect` (`src/app/detect/page.tsx`)**:
  - Permite selecionar uma imagem (PNG/JPG/JPEG), ajustar o *slider* de limiar Re-ID (30% a 95%, passo de 5%) e executar `POST /leopard/detect` com `top_k=3`.
  - Renderiza as detecções sobre a imagem através do `DetectionCanvas` (com suporte a `devicePixelRatio` e `ResizeObserver` para manter o alinhamento exato das coordenadas ao redimensionar a janela).
  - Para cada animal detectado, mostra cartão de identificação (verde) ou não identificação (âmbar com atalho para `/add`) e a lista dos candidatos mais próximos com barra percentual.
- **`/add` (`src/app/add/page.tsx`)**:
  - Formulário para cadastro de novo indivíduo com suporte a clique e *drag-and-drop* (PNG, JPG, JPEG ou WebP).
  - Após o cadastro bem-sucedido, exibe a *bounding box* detectada sobre a pré-visualização, a confiança da detecção e os metadados do embedding gerado.
- **`/list` (`src/app/list/page.tsx`)**:
  - Catálogo responsivo em grade (1 a 3 colunas) com busca textual, botão de atualização manual, cancelamento de requisições concorrentes via `AbortController` e paginação de 12 itens por página.

> **Nota**: O endpoint `POST /leopard/{code}/images` está implementado e testado no backend, podendo ser utilizado via Swagger UI (`/docs`) ou clientes HTTP, estando pronto para futura integração na UI.

---

## Como Executar Localmente

### Pré-requisitos

- **Docker** e **Docker Compose** (para o banco PostgreSQL + `pgvector`)
- **Python 3.12+** (desenvolvido com Python 3.14)
- **Node.js 20+** e **npm**
- Acesso à internet na primeira execução para o download dos pesos dos modelos no Hugging Face (`IDEA-Research/grounding-dino-tiny` e `BVRA/MegaDescriptor-T-224`). GPU NVIDIA com CUDA é opcional (o sistema faz fallback automático para CPU).

---

### Passo 1 — Subir o banco de dados (PostgreSQL + pgvector)

A partir da pasta `backend/`:

```bash
cd backend
docker compose up -d
```

Habilite a extensão `vector` no banco `detecta_leopardo` (necessária antes da primeira migração):

```bash
docker exec -it detecta-leopardo-db psql -U postgres -d detecta_leopardo -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

---

### Passo 2 — Configurar e iniciar o Backend

1. Crie e ative um ambiente virtual dentro de `backend/`:

   **Windows (PowerShell):**
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **Linux / macOS:**
   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Instale as dependências Python necessárias:

   ```bash
   pip install fastapi uvicorn sqlalchemy alembic pgvector "psycopg[binary]" pydantic python-dotenv python-multipart pillow torch torchvision transformers timm pytest
   ```

3. Configure o arquivo `backend/.env` (ajuste usuário/senha conforme o `backend/docker-compose.yml`):

   ```env
   DATABASE_URL=postgresql+psycopg://postgres:ronem_lavareda@localhost:5432/detecta_leopardo
   EMBEDDING_DIMENSION=768

   # Variáveis opcionais:
   # GROUNDING_DINO_MODEL_ID=IDEA-Research/grounding-dino-tiny
   # HF_HUB_OFFLINE=0
   ```

4. Execute as migrações do Alembic para criar as tabelas:

   ```bash
   alembic upgrade head
   ```

5. Inicie o servidor FastAPI:

   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

   A API estará disponível em `http://localhost:8000` (Swagger em `http://localhost:8000/docs`).

---

### Passo 3 — Configurar e iniciar o Frontend

Em outro terminal, a partir da pasta `frontend/`:

1. Configure o arquivo `frontend/.env`:

   ```env
   NEXT_PUBLIC_API_URL='http://localhost:8000'
   ```

2. Instale as dependências e inicie o servidor de desenvolvimento:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

3. Acesse `http://localhost:3000` no navegador.

> **CORS**: O backend permite requisições de `http://localhost:3000` por padrão (configurado em `backend/app/main.py`).

---

## Testes Automatizados

O backend conta com uma suíte de testes em `backend/tests/` escrita com `pytest`:

| Arquivo | Cobertura |
| :--- | :--- |
| `test_grounding_dino_detector.py` | Formatação das detecções, ordenação por confiança decrescente e tratamento de resultados vazios. |
| `test_leopard_registration.py` | Registro de leopardos, adição de imagens, validações (0 ou >1 detecções, código duplicado, arquivo inválido/corrompido), remoção de recorte no rollback de erro de banco e teste de integração real (`Grounding DINO` + `MegaDescriptor` + verificação de vetor 768d com norma L2 ≈ 1). |
| `test_leopard_reid.py` | Busca por distância de cosseno (`<=>`), filtragem por modelo/versão, deduplicação de candidatos com múltiplas imagens, comportamento abaixo/acima do limiar, múltiplas detecções simultâneas e banco vazio. |
| `test_leopard_listing.py` | Registro da rota OpenAPI, ordenação de registros e imagens, filtro `search`, paginação (`limit`/`offset`) e tratamento de erros. |

Para executar os testes (a partir de `backend/` com a `.venv` ativada):

```bash
pytest
```

> **Observação**: o teste `test_real_grounding_dino_and_megadescriptor_pipeline` define `HF_HUB_OFFLINE=1` e pressupõe que os modelos `IDEA-Research/grounding-dino-tiny` e `BVRA/MegaDescriptor-T-224` já estejam presentes no cache local do Hugging Face. Para executar apenas os testes unitários rápidos sem carregar os modelos reais:
> ```bash
> pytest -k "not test_real_grounding_dino_and_megadescriptor_pipeline"
> ```

---

## Licença

Este projeto está licenciado sob a **MIT License** — consulte o arquivo [LICENSE](./LICENSE) para mais detalhes.

Desenvolvido por **Matheus Nobre**.
