## The Winning Strategy in 30 Seconds

Use **all five sponsor/host tools** in a single pipeline — this is the #1 thing judges will notice:

| Tool | Role in Your Project | Why It Matters |
|------|---------------------|----------------|
| **Tamarind Bio** (co-host) | Protein folding, binder design, docking via simple API | Co-host's product — using it prominently = huge bonus |
| **BioRender** (co-host) | Publication-quality scientific figures & workflow diagrams via MCP | Co-host's product — makes your demo look professional |
| **Claude / Anthropic** (sponsor) | Orchestrating AI agent, biological reasoning, literature synthesis | The brain — extended thinking shows scientific reasoning |
| **OpenAI** (sponsor) | Vision analysis of pathology images, embeddings for RAG pipeline | Perception layer — analyze images + power paper search |
| **Modal** (sponsor) | Serverless GPU for heavy models (Geneformer, ESM3, Evo 2) | Compute layer — run foundation models that Tamarind doesn't host |

**The key insight**: Tamarind Bio's API replaces the need to self-host AlphaFold, RFdiffusion, ProteinMPNN, and DiffDock on Modal. This frees Modal for models Tamarind doesn't offer (Geneformer, scGPT, Evo 2) and lets you call protein design tools in 3 lines of code instead of spending hours on GPU deployment.

---

## How to Use Tamarind Bio (Co-Host) — Your Secret Weapon

Tamarind Bio provides a **managed API for 150+ bio-ML models** including the most important ones for drug discovery. No GPU setup, no Docker, no DevOps.

### What Tamarind Offers via API

- **AlphaFold / Protenix** — Protein structure prediction
- **RFdiffusion** — De novo protein backbone design (design binders for your cancer target)
- **RFdiffusion All-Atom** — Design proteins that bind small molecules
- **ProteinMPNN** — Inverse folding (design sequences for a given structure)
- **Boltz-1** — AlphaFold3-level complex prediction (open source, no restrictions)
- **RoseTTAFold All-Atom** — Predict protein + nucleic acid + small molecule complexes
- **DiffDock** — Molecular docking (predict where a drug binds)
- **AbLang + MPNN** — Antibody sequence design
- **ESM2 embeddings** — Protein language model features
- **GROMACS** — Molecular dynamics simulation
- **PROTEUS** — ML-assisted directed evolution

### The API is Dead Simple

```python
import requests
import time

API_KEY = "your_tamarind_api_key"
BASE_URL = "https://app.tamarind.bio/api/"
headers = {'x-api-key': API_KEY}

# Step 1: Submit a protein folding job
params = {
    "jobName": "fold_cancer_target",
    "type": "alphafold",  # or "boltz", "rfdiffusion", "diffdock", etc.
    "settings": {
        "sequence": "MALKSLVLLSLLVLVLLLVRVQPSLGKE...",  # Your target protein
        "numModels": 5,
        "numRecycles": 3
    }
}
response = requests.post(BASE_URL + "submit-job", headers=headers, json=params)
job_id = response.json()["jobId"]

# Step 2: Poll for results
while True:
    status = requests.get(BASE_URL + f"job/{job_id}", headers=headers).json()
    if status["status"] == "completed":
        break
    time.sleep(10)

# Step 3: Download the PDB structure file
result_url = status["results"]["pdb_url"]
```

### Tamarind Bio Pipeline for the Hackathon

The killer demo chains multiple Tamarind tools in sequence:

1. **AlphaFold** → Predict your cancer target protein's 3D structure
2. **RFdiffusion** → Design a novel binder protein for that target
3. **ProteinMPNN** → Optimize the binder's amino acid sequence
4. **Boltz-1** → Predict the target-binder complex structure
5. **DiffDock** → Validate drug binding poses

Each step is a single API call. Claude orchestrates the pipeline and explains the biology.

### Pro Tips for Hackathon Day

- **Sign up at tamarind.bio before March 8** and get your API key
- Ask the Tamarind team at the event if they're providing hackathon credits (they likely will as co-hosts)
- Tamarind jobs run on their cloud — no Modal GPU needed for these models
- Results include PDB files you can visualize with 3Dmol.js/Mol* in your Gradio frontend
- Use Tamarind's **Pipelines** feature to chain tools (submit → filter → next tool)

---

## How to Use BioRender (Co-Host) — Make Your Demo Look Like a Nature Paper

BioRender is the industry standard for scientific figures. Using it in your project shows judges you understand how science is actually communicated.

### BioRender MCP Connector

BioRender has an MCP (Model Context Protocol) connector that lets AI assistants search their library of 50,000+ scientifically accurate icons and templates:

- Search for icons: "Find icons for CAR-T cell therapy mechanisms"
- Search for templates: "Show me templates for protein aggregation pathways"
- Get CRISPR gene editing illustrations
- Find cancer biology pathway diagrams

### How to Integrate BioRender in Your Project

**Option A: Pre-build your scientific figures (recommended for hackathon)**

1. Sign up for a free BioRender account at biorender.com
2. Before the hackathon, create 3-4 key figures:
   - Your drug discovery pipeline workflow diagram
   - The cancer biology pathway you're targeting
   - A mechanism-of-action figure for your proposed therapy
   - A summary "graphical abstract" for your final presentation
3. Use BioRender's **AI figure generator** — type a text prompt describing your experimental protocol and it generates an editable diagram with scientifically accurate icons
4. Export as PNG/SVG and embed in your Gradio demo as context panels

**Option B: Live BioRender integration during demo**

1. Use the BioRender MCP connector in Claude to search for relevant icons/templates in real time
2. Show how your AI agent can find and suggest appropriate scientific illustrations for its findings
3. This demonstrates a full "AI scientist" workflow: discover → reason → visualize → communicate

**Option C: Use BioRender for your demo presentation**

1. Create your 3-minute demo slides entirely in BioRender
2. Use their templates for clinical study designs, drug discovery workflows, etc.
3. This looks 10x more professional than PowerPoint and shows you know the bio space

### What to Build with BioRender

- **Pipeline visualization**: Create a figure showing data flowing from cBioPortal → Claude reasoning → Tamarind protein design → 3D visualization
- **Mechanism of action**: Illustrate HOW your proposed drug target works in the cancer pathway
- **Graphical abstract**: A single-panel summary figure for your project (judges love these)
- **Protocol figure**: Show the step-by-step experimental workflow your AI system designs

---

## Sponsor Tool Integration: Claude + OpenAI + Modal

### Claude API (Anthropic) — The Orchestrating Brain

Claude serves as the central reasoning agent using tool use and extended thinking.

**Key capabilities for the hackathon:**
- **Extended thinking** (64K token budget): Claude reasons through complex biological mechanisms step by step — showing this chain to judges demonstrates scientific depth
- **Tool use**: Claude decides when to call Tamarind for protein folding, Modal for foundation models, or database APIs for data
- **Built-in MCP connectors** (via Claude for Life Sciences): PubMed, bioRxiv, ClinicalTrials.gov, ChEMBL, Open Targets, UniProt
- **Opus 4.6**: Handles protein sequences, gene names, and pathway analysis natively

**Integration pattern:**
```python
import anthropic

client = anthropic.Anthropic()

# Claude as the orchestrating agent with tools
tools = [
    {"name": "query_cbioportal", "description": "Query cancer genomics data"},
    {"name": "run_tamarind", "description": "Run protein design/folding via Tamarind Bio API"},
    {"name": "search_pubmed", "description": "Search biomedical literature"},
    {"name": "run_modal_gpu", "description": "Run GPU models on Modal"},
    {"name": "search_biorender", "description": "Find scientific illustrations via BioRender"},
]

response = client.messages.create(
    model="claude-sonnet-4-5-20250514",
    max_tokens=16000,
    tools=tools,
    messages=[{
        "role": "user",
        "content": "Identify novel drug targets for adrenocortical carcinoma and design a therapeutic binder"
    }]
)
```

### OpenAI API — Perception & Retrieval

**Two specific roles:**

1. **GPT-4o Vision**: Analyze pathology/histology images, interpret UMAP plots, read gene expression heatmaps
2. **text-embedding-3-large**: Build RAG pipeline over biomedical papers

**Pre-hackathon setup (March 7):**
```python
from openai import OpenAI
import chromadb

client = OpenAI()
chroma = chromadb.PersistentClient(path="./paper_db")
collection = chroma.create_collection("cancer_papers")

# Embed 500+ PubMed abstracts about your target disease
for abstract in abstracts:
    embedding = client.embeddings.create(
        model="text-embedding-3-large",
        input=abstract["text"]
    ).data[0].embedding
    collection.add(
        ids=[abstract["pmid"]],
        embeddings=[embedding],
        documents=[abstract["text"]],
        metadatas=[{"title": abstract["title"], "year": abstract["year"]}]
    )
```

Cost: ~$0.50 for 500 abstracts. During the demo, each query retrieves relevant passages and feeds them to Claude for grounded reasoning.

### Modal — Serverless GPU for Models Tamarind Doesn't Host

Since Tamarind handles AlphaFold, RFdiffusion, ProteinMPNN, and DiffDock, use Modal for:

- **Geneformer** (in silico gene perturbation — the killer feature for target discovery)
- **scGPT** (single-cell foundation model for tumor cell type analysis)
- **Evo 2** (genomic foundation model for pathogenicity prediction)
- **ESM3** (protein generation beyond what Tamarind offers)
- **Custom analysis pipelines** (Scanpy for single-cell, pandas for genomics)

**Modal has official bio examples ready to deploy:**
- `modal-examples/protein-folding/chai1.py` — Chai-1 protein folding
- Modal ESM3 + Gradio + Mol* dashboard example
- Per-second billing, $30/month free tier

```python
import modal

app = modal.App("bio-hackathon")
image = modal.Image.debian_slim().pip_install("geneformer", "scanpy", "torch")

@app.function(gpu="A100", image=image)
def run_geneformer_perturbation(gene_list, cancer_type):
    """In silico knockout of genes to find drug targets"""
    # Load Geneformer v2 cancer model
    # Run perturbation analysis
    # Return ranked target list
    pass
```

---

## The Best Public Datasets (Hackathon-Ready)

| Dataset | What It Has | Access | Size |
|---------|------------|--------|------|
| **cBioPortal** | Mutations, expression for 460+ cancer studies including rare cancers (ACC, cholangiocarcinoma, uveal melanoma) | REST API, no registration | 10-100 MB per study |
| **DepMap** | CRISPR gene dependency for 17,386 genes across 1,086 cell lines + PRISM drug repurposing (4,518 drugs) | Direct CSV download | ~200 MB total |
| **ScPCA Portal** | Single-cell RNA-seq for 500+ pediatric tumor samples across 50+ cancer types | AnnData (.h5ad) download | 100 MB - 1 GB per project |
| **CZ CELLxGENE** | 1,284+ curated scRNA-seq datasets queryable by disease/tissue/gene | `pip install cellxgene-census` | Cloud-based queries |
| **AlphaFold DB** | 214M predicted protein structures | REST API by UniProt ID | Instant |
| **COSMIC** | Cancer Gene Census (723 driver genes) | Free registration export | Small CSV |

**Pre-download by March 7**: DepMap CSVs, ScPCA AnnData for your cancer type, COSMIC gene census.

---

## Key GitHub Repos

| Repo | Stars | What It Does | Use For |
|------|-------|-------------|---------|
| **chaidiscovery/chai-lab** | ~1,846 | Protein-ligand-DNA complex structure prediction | Predicting drug-target binding (also available via Tamarind) |
| **evolutionaryscale/esm** | High | ESM3 protein language model, ESM C embeddings | Protein generation, embeddings (deploy on Modal) |
| **mims-harvard/TDC** | High | Drug discovery datasets in 3 lines of code | Loading ADMET, drug-target interaction data |
| **mims-harvard/TxAgent** | 569 | Therapeutic reasoning agent with 211 biomedical tools | Inspiration for agent architecture |
| **gcorso/DiffDock** | ~1,400 | Diffusion-based molecular docking | Drug binding prediction (also available via Tamarind) |
| **bowang-lab/scGPT** | High | Single-cell foundation model | Tumor cell type annotation (deploy on Modal) |
| **gradio-app/gradio** | 41,866 | Web UI in 5 lines of Python | Demo frontend |
| **3dmol/3Dmol.js** | High | WebGL molecular visualization | 3D protein viewer in your demo |
| **microsoft/BioGPT** | 4,500+ | Biomedical NLP | Extract drug-target interactions from text |
| **cong-lab/crispr-gpt-pub** | — | CRISPR experiment design agent | Gene therapy copilot architecture |

---

## Frontier Papers to Reference

| Paper | Venue | Key Idea | Hackathon Use |
|-------|-------|----------|---------------|
| **Geneformer v2** | bioRxiv 2024 | In silico gene perturbation on 14M cancer transcriptomes | Find drug targets for rare cancers with minimal patient data |
| **ESM3** | Science, Jan 2025 | Protein language model that generates novel proteins by prompting | Design therapeutic proteins in real time |
| **Evo 2** | bioRxiv, Feb 2025 | 40B parameter genomic model predicting pathogenic mutations | Predict cancer variant pathogenicity |
| **CRISPR-GPT** | Nature BME, Jul 2025 | Multi-agent LLM for CRISPR experiment design | Gene therapy copilot inspiration |
| **AlphaFold 3** | Nature, May 2024 | 50%+ improvement in protein-ligand prediction | Architectural blueprint (use Boltz-1 via Tamarind as open alternative) |
| **PERCEPTION** | Nature Cancer, Apr 2024 | Predict patient drug response from single-cell RNA-seq | Clone-level drug sensitivity mapping |
| **TxAgent** | arXiv 2025 | Therapeutic reasoning agent with 211 tools, 92.1% accuracy | Agent architecture inspiration |

---

## Top 3 Project Ideas (Updated with Tamarind + BioRender)

### IDEA 1: "Rare Cancer Target Hunter" — STRONGEST BET

**Pitch**: "An AI system that discovers novel drug targets for rare cancers, designs therapeutic binders, and explains its reasoning — all in real time."

**Disease**: Adrenocortical carcinoma (ACC) — <200 cases/year in the US, poor prognosis, excellent TCGA data.

**The pipeline (uses ALL 5 tools):**

```
User enters "adrenocortical carcinoma"
    ↓
[Claude] Queries cBioPortal API → gets recurrent mutations in TCGA-ACC
    ↓
[Claude] Cross-references with DepMap CRISPR dependencies
    → Finds genes both mutated AND essential (candidate targets)
    ↓
[Tamarind Bio] AlphaFold → Predicts 3D structure of top target protein
    ↓
[Tamarind Bio] RFdiffusion → Designs a novel binder backbone for the target
    ↓
[Tamarind Bio] ProteinMPNN → Optimizes binder sequence
    ↓
[Tamarind Bio] Boltz-1 → Predicts target-binder complex structure
    ↓
[OpenAI] RAG retrieves relevant papers from ChromaDB
    → Claude synthesizes findings with literature citations
    ↓
[Modal] Geneformer perturbation validates the target computationally
    ↓
[BioRender] AI-generated mechanism-of-action figure for the presentation
    ↓
[Gradio + 3Dmol.js] Interactive 3D protein visualization + chat interface
```

**Build time**: ~7 hours
- Night before: Pre-download DepMap CSVs, embed papers in ChromaDB, create BioRender figures
- Hours 1-3: Claude agent loop + cBioPortal/DepMap cross-referencing
- Hours 3-5: Tamarind Bio API integration (fold → design → dock)
- Hours 5-7: Gradio UI with Mol* 3D viewer + BioRender figure panels

**Why it wins**: Uses every sponsor/host tool naturally. Live end-to-end pipeline from disease name to designed therapeutic. 3D protein visualization is visually stunning. Extended thinking shows scientific reasoning. BioRender figures make the presentation look like a Nature paper.

---

### IDEA 2: "Single-Cell Drug Oracle" for Pediatric Glioblastoma

**Pitch**: "Upload pediatric brain tumor data, identify resistant cell populations, and predict personalized combination therapies."

**Disease**: Pediatric high-grade glioma — leading cause of cancer death in children, almost no targeted therapies.

**Pipeline:**

```
Load ScPCA glioblastoma single-cell data
    ↓
[Modal] scGPT/Scanpy → Cluster tumor cells into subtypes (AC, NPC, OPC, MES)
    ↓
[Modal] Geneformer perturbation → Find vulnerability genes per subtype
    ↓
[Claude] Cross-reference vulnerabilities with PRISM drug database
    → Propose subtype-specific drug combinations
    ↓
[Tamarind Bio] AlphaFold → Predict structures of top vulnerability proteins
    ↓
[Tamarind Bio] DiffDock → Validate drug-target binding for proposed drugs
    ↓
[OpenAI Vision] Analyze generated UMAP plots and heatmaps
    ↓
[BioRender] Create tumor microenvironment figure with cell subtypes
    ↓
[Gradio] Interactive UMAPs with drug sensitivity overlays
```

**Why it wins**: Emotionally resonant (pediatric cancer), visually rich (colorful UMAP plots), scientifically rigorous (subtype-specific therapy). BioRender tumor diagrams make the biology accessible to non-expert judges.

---

### IDEA 3: "AI Protein Therapy Designer"

**Pitch**: "Watch an AI design a cancer drug from scratch — from target identification to 3D binding prediction — in under 5 minutes."

**Disease**: Cholangiocarcinoma (bile duct cancer) targeting IDH1 R132H mutation.

**Pipeline:**

```
User specifies target: "mutant IDH1 in cholangiocarcinoma"
    ↓
[Claude] Retrieves protein sequence from UniProt + mutation data from COSMIC
    ↓
[Tamarind Bio] AlphaFold → Wild-type structure
[Tamarind Bio] AlphaFold → Mutant structure (with R132H)
    → Structural comparison highlights affected regions
    ↓
[Tamarind Bio] RFdiffusion → Design binder backbone targeting mutation site
    ↓
[Tamarind Bio] ProteinMPNN → Optimize binder sequence
    ↓
[Tamarind Bio] Boltz-1 → Predict binder-target complex
    ↓
[Modal] ESM3 → Generate alternative therapeutic protein candidates
    ↓
[OpenAI] Embed and search IDH1 inhibitor literature
    ↓
[Claude] Explain design rationale by analyzing binding interface
    ↓
[BioRender] Mechanism figure: how mutant IDH1 drives cancer → how binder blocks it
    ↓
[Gradio + Mol*] Side-by-side 3D: wild-type vs mutant vs designed complex
```

**Why it wins**: Most visually spectacular. Watching a protein materialize on screen is jaw-dropping. Tamarind handles the entire protein design pipeline. BioRender explains the biology for non-expert judges.

---

## Pre-Hackathon Checklist (March 7)

### Accounts & API Keys
- [ ] Tamarind Bio account + API key (tamarind.bio → sign up → API docs)
- [ ] BioRender free account (biorender.com)
- [ ] Anthropic API key (test with a Claude call)
- [ ] OpenAI API key (test embeddings)
- [ ] Modal token (`pip install modal && modal token new`)

### Data Pre-download
- [ ] DepMap gene dependency CSVs + PRISM drug data (~200 MB) from depmap.org/portal
- [ ] ScPCA AnnData files for your chosen cancer type (~100 MB - 1 GB)
- [ ] COSMIC Cancer Gene Census export (723 genes, free registration)
- [ ] Pre-embed 500+ PubMed abstracts into ChromaDB using OpenAI embeddings

### Pre-deploy
- [ ] Test Tamarind API with a simple AlphaFold job (verify it completes)
- [ ] Run Modal Chai-1/ESM3 examples once to cache model weights
- [ ] Set up Gradio skeleton app with 3Dmol.js/Mol* viewer

### BioRender Figures (Pre-build)
- [ ] Drug discovery pipeline workflow diagram
- [ ] Cancer biology pathway for your target disease
- [ ] Graphical abstract template (fill in results day-of)

### Environment
- [ ] `pip install anthropic openai modal chromadb gradio py3Dmol scanpy pandas biopython requests`
- [ ] Prepare 2-3 compelling demo queries that showcase the full pipeline
- [ ] Read 3-5 key papers about your chosen rare cancer

### Day-Of Strategy
- 8:00-9:30: Set up, verify all API keys work, find teammates
- 9:30-10:00: Pitch your idea during team formation (mention you use ALL sponsor tools)
- 10:00-13:00: Build core agent loop + Tamarind pipeline
- 13:00-15:00: Add Modal GPU models + OpenAI RAG
- 15:00-17:00: Gradio UI + BioRender integration + polish
- 17:00-18:00: Rehearse demo, prepare slides with BioRender figures
- 18:15: Submit

---

## Total Estimated API Costs

| Service | Usage | Cost |
|---------|-------|------|
| Claude API | ~50 agent calls with extended thinking | ~$10-15 |
| OpenAI embeddings | 500 abstracts + queries | ~$1 |
| OpenAI GPT-4o Vision | ~10 image analyses | ~$2 |
| Modal GPU | A100 for Geneformer/scGPT (~2 hrs) | ~$5-10 |
| Tamarind Bio | 10-20 protein design jobs | Check hackathon credits |
| BioRender | Free tier (5 graphics) | Free |
| **Total** | | **~$20-30** (+ hackathon credits) |

---

## Conclusion

The winning formula is clear: **Tamarind Bio handles the protein design pipeline via simple API calls, BioRender makes your science communication publication-quality, Claude orchestrates everything with visible reasoning, OpenAI handles perception and retrieval, and Modal runs the foundation models Tamarind doesn't host.** No other team at this hackathon will use all five tools this naturally. Pick adrenocortical carcinoma or pediatric glioblastoma, follow the pipeline, and build the orchestration layer well. The foundation models will do the biology — your job is to make them sing together.
