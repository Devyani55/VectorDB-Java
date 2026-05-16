# VectorDB — Java Port

A complete Java port of the original C++ VectorDB project.
Same features, same REST API, same frontend — no C++ compiler needed.

## What's Different from the C++ Version

| Aspect         | C++ Original        | Java Port               |
|---------------|---------------------|-------------------------|
| Compiler       | g++ (MSYS2)         | javac (JDK 11+)         |
| HTTP library   | httplib.h (bundled) | com.sun.net.httpserver  |
| HTTP client    | httplib.h           | java.net.http.HttpClient|
| JSON           | Manual parsing      | Manual parsing          |
| Dependencies   | None                | None (JDK only)         |
| Output         | db.exe              | out/Main.class          |

Everything else is identical: HNSW, KD-Tree, BruteForce, Ollama RAG pipeline,
all REST endpoints, all demo data.

---

## Prerequisites

1. **Java 11+** — Download from https://adoptium.net (free, click "Latest LTS")
2. **Git** — https://git-scm.com/download/win
3. **Ollama** (optional, for RAG/AI features) — https://ollama.com

---

## Setup (Windows)

### Step 1 — Install Java 11+

1. Go to https://adoptium.net and download the **Windows x64 .msi installer**
2. Run it — it automatically adds `java` to your PATH
3. Open PowerShell and verify:
   ```
   java -version
   ```
   You should see something like `openjdk version "21.x.x"`

### Step 2 — Clone the original repo (for index.html)

```
git clone https://github.com/perryvegehan/Your-OWN-AI.git original
```

Copy `index.html` from the cloned folder into this `VectorDB-Java` folder.

### Step 3 — Install Ollama (for AI/RAG features)

1. Go to https://ollama.com → Download for Windows
2. Open PowerShell and run:
   ```
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

### Step 4 — Compile & Run

Double-click `compile.bat` → then double-click `start.bat`

Or via PowerShell:
```
.\compile.bat
.\start.bat
```

Open http://localhost:8080 in your browser.

---

## Project Structure

```
VectorDB-Java/
├── src/
│   └── Main.java      ← Complete Java backend (all algorithms + REST API)
├── index.html         ← Frontend (copy from original repo)
├── compile.bat        ← Windows compile script
├── start.bat          ← Windows run script
└── README.md          ← This file
```

---

## REST API (identical to C++ version)

### Demo Vector Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | /search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw | K-NN search |
| POST   | /insert  | Insert a demo vector |
| DELETE | /delete/:id | Delete by ID |
| GET    | /items   | List all demo vectors |
| GET    | /benchmark?v=...&k=5&metric=cosine | Compare all 3 algorithms |
| GET    | /hnsw-info | HNSW graph structure |
| GET    | /stats   | Database statistics |

### Document & RAG Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST   | /doc/insert | Embed and store document via Ollama |
| GET    | /doc/list   | List all stored documents |
| DELETE | /doc/delete/:id | Delete document chunk |
| POST   | /doc/search | Semantic search (retrieval only) |
| POST   | /doc/ask    | Full RAG: retrieve + generate answer |
| GET    | /status     | Ollama status |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `java: command not found` | Install JDK from adoptium.net and restart terminal |
| `Main.class not found` | Run compile.bat first |
| `index.html not found` | Copy index.html from the original repo into this folder |
| Ollama OFFLINE | Run `ollama serve` in a separate terminal |
| Port 8080 in use | `netstat -ano \| findstr 8080` then `taskkill /PID <pid> /F` |
| LLM is slow | Run `ollama pull llama3.2:1b` and change genModel in Main.java line ~280 |

---

## License

MIT
