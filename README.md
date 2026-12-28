# APS Assignment 3 — Fourier & FFT Visual Studio

Aplicație modulară în Python pentru proiectul de la materia **Advanced Problem Solving** (UBB, AI, Anul 1), construită în jurul transformatei Fourier rapide (Cooley–Tukey FFT/IFFT implementată de la zero) și a aplicațiilor sale pe contururi, polinoame, semnale audio și imagini[cite: 1, 2].

## Funcționalități planificate
- **Framework FFT / IFFT de la zero**: implementare Cooley–Tukey ($O(n \log n)$) și inversa sa, cu suport pentru cazuri non-putere-a-lui-2 documentat explicit[cite: 1].
- **Multiplicarea polinoamelor**: verificare a framework-ului FFT prin înmulțirea polinoamelor și comparație cu abordarea naivă $O(n^2)$[cite: 1].
- **Desenare cu vectori rotitori (epicycles)**: extragerea unui contur continuu alb-negru, calculul coeficienților Fourier și animație[cite: 1].
- **Procesare audio prin FFT**: reducerea zgomotului de fond și explorarea *Cocktail Party Problem* (cu documentarea explicită a limitărilor și ipotezelor metodei)[cite: 1].
- **Compresie de imagini prin FFT**: trunchierea coeficienților în domeniul frecvență și evaluarea calității/ratei de compresie[cite: 1].
- **Convoluție 2D prin FFT**: convoluția a două semnale/imagini cu padding corespunzător și analiza speedup-ului[cite: 1].

## Cerințe preliminare
- **Python**: 3.11+
- **Git** și acces la repository-ul GitHub
- Sistem de operare: Windows (PowerShell/CMD), Linux sau macOS

## Instalare și reproducibilitate (de la zero)

Toți pașii de mai jos au fost gândiți astfel încât proiectul să poată fi replicat integral fără intervenții manuale ascunse:

```bash
git clone <URL_REPO>
cd aps-fft-studio

python -m venv .venv
```

Activarea mediului virtual:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Instalarea dependențelor:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Rulare

### Interfață vizuală
```bash
python -m src.presentation.app_ui
```

### CLI (opțional, pentru automatizări / verificări rapide)
```bash
python -m src.presentation.cli --help
```

## Testare și rapoarte de coverage

Proiectul folosește `pytest` și `pytest-cov` pentru teste unitare și de integrare, exportând rapoarte în `docs/coverage/`[cite: 2]:

```bash
pytest --cov=src --cov-report=term-missing --cov-report=html:docs/coverage/html --cov-report=xml:docs/coverage/coverage.xml
```

Verificare stil / lint:

```bash
ruff check src tests
```

## Arhitectură (3-Tier + SRP)

Codul respectă principiul Single Responsibility, coeziune ridicată și cuplaj redus[cite: 2]:

- **`src/domain/` (Domain / Matematică pură)**: algoritmi FFT/IFFT, polinoame, convoluție 2D, epicicluri, procesare audio, compresie imagini (fără I/O sau UI).
- **`src/application/` (Application / Orchestrare & Validare)**: validări stricte de intrare (formate, dimensiuni, valori finite, limite) și coordonarea cazurilor de utilizare.
- **`src/infrastructure/` (Infrastructure / I/O)**: citire și scriere pentru fișiere audio, imagini și contururi.
- **`src/presentation/` (Presentation)**: interfață vizuală și CLI, conectate exclusiv la `application`.

## Documentație și structură

```text
docs/
├── architecture.md       # decizii arhitecturale, complexitate și limitări
├── user_manual.md        # manual pas cu pas pentru toate funcționalitățile UI
├── screenshots/          # capturi de ecran reale din aplicație
└── coverage/             # rapoarte HTML/XML de acoperire a testelor
tests/
├── unit/                 # teste unitare
└── integration/          # teste de integrare end-to-end
```

## Workflow Git, originalitate și etică academică

- Dezvoltarea se face incremental pe branch-uri mici, cu commit-uri atomice și Pull Request-uri pe parcursul semestrului (fără „maraton” final)[cite: 2].
- Tot codul, textele și capturile trebuie să fie originale; orice sursă matematică sau referință consultată se menționează explicit în `docs/architecture.md`[cite: 1, 2].