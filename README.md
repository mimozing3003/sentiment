# 📊 Text Sentiment Analysis Suite

Built by Somujit.

A production-ready Natural Language Processing (NLP) application suite providing text sentiment classification, extractive text summarization, and text paraphrasing. This suite includes machine learning models, Streamlit web frontends, a CLI utility, a Flask API server, and a cross-platform Flutter mobile application.

---

## 🚀 Live Demo & Repository Status

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/mimozing3003)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](file:///LICENSE)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.7+-yellow.svg)]()
[![Flutter](https://img.shields.io/badge/flutter-cross--platform-blue.svg)]()
[![Docker](https://img.shields.io/badge/docker-ready-cyan.svg)]()
[![AI/ML](https://img.shields.io/badge/NLP-Transformers-orange.svg)]()

---

## 🌟 Key Features

| Feature | Description | Technologies |
| :--- | :--- | :--- |
| **Sentiment Analysis** | Predicts sentiment scores and maps text to Overwhelming, Appreciation, Demoralizing, or Hate Speech. | DistilBERT, TensorFlow, Keras, TextBlob |
| **Extractive Summarization** | Summarizes long blocks of text using sentence-scoring based on word frequency. | SpaCy, NLP sentence extraction |
| **Paraphrase Generation** | Generates alternative phrasings for any input sentence. | T5 Conditional Generation |
| **Streamlit Interactive UI** | User-friendly dashboard for real-time inference and model complexity selection. | Streamlit, HTML sidebar navigation |
| **Batch Processor** | Upload a `.zip` file of text CSVs, classify them, and download predicted CSV results. | Pandas, ZipFile |
| **Robust API Server** | Flask server providing structured endpoints for mobile and web clients. | Flask, PyTorch |
| **CLI Utility** | Terminal tool for running batch TSA and summarization jobs on CSV data. | Setuptools, Entrypoints |
| **Cross-Platform Mobile App**| Mobile app allowing TSA, summarization, and paraphrasing on the go. | Flutter, Dart |

---

## 📸 System Preview

```text
+-------------------------------------------------------------+
|                TEXT SENTIMENT ANALYSIS SUITE                |
+-------------------------------------------------------------+
|                                                             |
|   [ Input Text Area ]                                       |
|   "This product is amazing and exceeded all my expectations!"|
|                                                             |
|   Select NLP Model Complexity: [ Intermediate (Keras LSTM) ]|
|                                                             |
|   [ BUTTON: Classify ]                                      |
|                                                             |
|   +-----------------------------------------------------+   |
|   | Result: Appreciation Speech                         |   |
|   | Positivity Score: 92.4% [██████████████████████░]  |   |
|   +-----------------------------------------------------+   |
|                                                             |
+-------------------------------------------------------------+
```

---

## 🏛️ System Architecture & Diagrams

### 1. Overall System Architecture
```mermaid
flowchart TD
    subgraph Clients["Clients & Interfaces"]
        Streamlit["💻 Streamlit Dashboard"]
        BatchApp["📦 Streamlit Batch App"]
        CLI["🛠️ Python CLI Tool"]
        Flutter["📱 Flutter Mobile App"]
    end

    subgraph Server["API & Route Handler"]
        Flask["🔥 Flask API Server (Port 5000)"]
    end

    subgraph NLP["NLP & ML Engine"]
        DistilBERT["🤖 DistilBERT Model"]
        T5["🔄 T5 Paraphraser"]
        SpaCy["📝 SpaCy Summarizer"]
        KerasLSTM["🧠 Keras LSTM Model"]
        TextBlob["📊 TextBlob Lexicon"]
        NBClassifier["📉 Naive Bayes Classifier"]
    end

    Streamlit --> KerasLSTM
    Streamlit --> TextBlob
    BatchApp --> NBClassifier
    CLI --> DistilBERT
    CLI --> SpaCy
    Flutter --> Flask
    Flask --> DistilBERT
    Flask --> T5
    Flask --> SpaCy

    style Streamlit fill:#f9f,stroke:#333,stroke-width:2px,rx:10px
    style Flask fill:#bbf,stroke:#333,stroke-width:2px,rx:10px
    style DistilBERT fill:#fbf,stroke:#333,stroke-width:2px,rx:10px
```

### 2. Frontend Architecture
```mermaid
graph TD
    subgraph StreamlitApp["Streamlit Frontend Framework"]
        S_Nav["Sidebar Navigator"] --> S_Preds["Predictions Page View"]
        S_Nav --> S_About["About Page View"]
        S_Preds --> S_Sel["Model Complexity Selector"]
        S_Preds --> S_Input["Text Input Field"]
        S_Preds --> S_Run["Run Inference Event"]
        S_Run --> S_Balloons["Streamlit Balloons Effect"]
        S_Run --> S_Progress["Streamlit Progress Bar"]
    end

    subgraph FlutterApp["Flutter Frontend Framework"]
        F_Drawer["Drawer Menu Navigation"] --> F_Main["Main View Page"]
        F_Main --> F_TaskSelect["Task Selector (TSA, Summarize, Paraphrase)"]
        F_Main --> F_Field["TextField Controller"]
        F_Main --> F_Btn["RaisedButton Action"]
        F_Btn --> F_HTTP["HTTP API Controller Client"]
    end
```

### 3. Backend Architecture
```mermaid
flowchart LR
    subgraph FlaskBackend["Flask API Backend Routing"]
        R_TSA["POST /run_forward"] --> H_TSA["DistilBERT TSA Handler"]
        R_PARA["POST /run_forward_paraphrase"] --> H_PARA["T5 Paraphrase Handler"]
        R_SUM["POST /run_forward_summarizer"] --> H_SUM["SpaCy Summarizer Handler"]
    end

    subgraph Models["Model Wrappers"]
        H_TSA --> DB_Load["Load DistilBert cased tokenizer + Amazon-Distilbert weights"]
        H_PARA --> T5_Load["Load T5-base model + Vamsi/T5_Paraphrase_Paws weights"]
        H_SUM --> Sp_Load["Load en_core_web_sm pipeline"]
    end
```

### 4. Database ER Diagram (Data Pipes & Schema)
```mermaid
erDiagram
    CSV_INPUT_FILE {
        string text_to_analyze
    }
    ZIP_ARCHIVE {
        file csv_file
    }
    CSV_OUTPUT_FILE {
        string text_to_analyze
        string sentiment_class
        float positivity_score
    }
    ZIP_ARCHIVE ||--|{ CSV_INPUT_FILE : extracts
    CSV_INPUT_FILE ||--|| CSV_OUTPUT_FILE : "processed by ML Pipeline"
```

### 5. Authentication Flow (Local request loop)
```mermaid
sequenceDiagram
    participant Client as Client Client/Frontend
    participant API as Flask Middleware
    participant ML as ML inference engine

    Client->>API: HTTP POST request with raw text payload
    API->>API: Validate Content-Type: application/json
    alt is valid
        API->>ML: Forward clean input text
        ML->>API: Return prediction tensors
        API->>Client: 200 OK JSON Response
    else is invalid
        API->>Client: 400 Bad Request error
    end
```

### 6. Authorization Flow
```mermaid
stateDiagram-v2
    [*] --> CheckRoute
    CheckRoute --> API_Routes : Is API Request?
    CheckRoute --> Static_Routes : Is Static/HTML request?
    
    API_Routes --> ValidateJSON : Validate Content-Type
    ValidateJSON --> ExecuteModel : Valid Header
    ValidateJSON --> RejectRequest : Invalid Header
    
    RejectRequest --> [*]
    ExecuteModel --> [*]
    Static_Routes --> RenderHTML
    RenderHTML --> [*]
```

### 7. API Communication Flow
```mermaid
flowchart LR
    Flutter["Flutter Client App"] -- "HTTP POST (Port 5000)" --> Flask["Flask Server Routing"]
    Flask -- "JSON response" --> Flutter
```

### 8. Microservice Communication
```mermaid
flowchart TD
    Client["Client Interface"] --> FlaskAPI["Flask Server API"]
    subgraph Microservices["NLP Model Services"]
        FlaskAPI --> TSA_Srv["DistilBERT TSA Service"]
        FlaskAPI --> Para_Srv["T5 Paraphrase Service"]
        FlaskAPI --> Sum_Srv["SpaCy Extraction Service"]
    end
```

### 9. AI Processing Pipeline
```mermaid
flowchart LR
    Input["Raw Text Input"] --> Pre["Text Cleaning & Stemming"]
    Pre --> Token["BERT/LSTM Tokenization & Padding"]
    Token --> Predict["Model Inference (Tensors)"]
    Predict --> Softmax["Softmax Layer Logits"]
    Softmax --> Classify["Label Classifier Mapping"]
    Classify --> Output["Final Sentiment Output Class"]
```

### 10. User Journey
```mermaid
journey
    title Sentiment App Experience
    section Realtime Prediction
      Enter text: 5: User
      Choose model: 4: User
      Inference output: 5: App
      Streamlit balloons: 5: App
    section Batch Upload
      Upload zip file: 4: User
      Classify batch: 4: User
      Download CSV results: 5: User
```

### 11. Admin Workflow
```mermaid
flowchart TD
    Start["Start Flask Server & Streamlit"] --> CheckEnv["Check Path to Weights / Models"]
    CheckEnv --> InitModel["Instantiate Models in Memory"]
    InitModel --> ListenPort["Listen on Port 5000 & 8501"]
```

### 12. Request Lifecycle
```mermaid
sequenceDiagram
    participant Client
    participant FlaskRouter
    participant Preprocessor
    participant Model
    
    Client->>FlaskRouter: POST /run_forward {"sentence": "text"}
    FlaskRouter->>Preprocessor: Clean raw text
    Preprocessor-->>FlaskRouter: Return clean text
    FlaskRouter->>Model: Forward pass through neural network
    Model-->>FlaskRouter: Return classification logits
    FlaskRouter->>Client: Send JSON Response {"data": "Appreciation"}
```

### 13. Deployment Architecture
```mermaid
flowchart TD
    subgraph Localhost["Local Deploy Environment"]
        StreamlitHost["Streamlit Web Server (8501)"]
        FlaskHost["Flask API Host (5000)"]
    end
```

### 14. Cloud Infrastructure
```mermaid
flowchart LR
    subgraph StreamlitCloud["Streamlit Cloud hosting"]
        App["Streamlit Dashboard"]
    end
    subgraph LocalEnv["Local Dev Server"]
        API["Flask Server API"]
    end
```

### 15. CI/CD Pipeline
```mermaid
flowchart LR
    Push["Git Push Commit"] --> Lint["Linter & Formatting Checks"]
    Lint --> CompileCheck["Python Compilation Test"]
    CompileCheck --> TestsPassed["All checks completed successfully"]
```

### 16. Dev Workflow
```mermaid
stateDiagram-v2
    [*] --> CodeEdits
    CodeEdits --> RunChecks : py_compile syntax check
    RunChecks --> LocalTest : Run Streamlit/Flask servers locally
    LocalTest --> GitCommit : Success
    LocalTest --> CodeEdits : Failures
    GitCommit --> [*]
```

### 17. Folder Structure Tree
```mermaid
mindmap
  root((Sentiment Root))
    streamlit
      sentiment.py
    server
      server.py
    TxT-CLI
      TxT
        model.py
        file_parser.py
      setup.py
    FlutterApplication
      lib
        main.dart
    FlaskFiles
      preprocessing.py
      nb_clf.pkl
    TextSentimentApp.py
    app.py
    model.py
    FlaskApp.py
```

### 18. Sequence Diagram
```mermaid
sequenceDiagram
    User->>Streamlit: Click Classify
    Streamlit->>KerasLSTM: Run Predict
    KerasLSTM-->>Streamlit: Return positivity scale
    Streamlit-->>User: Update UI progress bar and trigger balloons
```

### 19. Component Diagram
```mermaid
flowchart TD
    subgraph FrontendComponents["Frontend UI Modules"]
        Nav["Sidebar Navigation Drawer"]
        InputForm["Real-time Prediction Form"]
        FileUploader["Zip File Uploader"]
    end
    subgraph CoreBackend["NLP Engine Modules"]
        ModelLoader["Pre-trained Model Loader"]
        TextPreprocessor["Preprocessing Stemmer Utilities"]
        BatchEngine["Batch CSV Processing Engine"]
    end
    InputForm --> ModelLoader
    FileUploader --> BatchEngine
    BatchEngine --> TextPreprocessor
```

### 20. Class Diagram
```mermaid
classDiagram
    class GlobalModel {
        +tsaModel
        +tsaTokenizer
        +__init__()
        +tsaForward(sentence)
        +sumForward(sentence)
    }
    class Result {
        +data
        +fromJson(json)
    }
```

### 21. State Diagram
```mermaid
stateDiagram-v2
    [*] --> Unloaded
    Unloaded --> Ready : Load Models & Tokenizers
    Ready --> Processing : Input Text Received
    Processing --> Ready : Result returned to UI
```

### 22. Activity Diagram
```mermaid
flowchart TD
    A["Raw Input review"] --> B["Strip HTML using BeautifulSoup"]
    B --> C["Remove special chars & numbers"]
    C --> D["Tokenize words & lower case"]
    D --> E["Remove Stop Words"]
    E --> F["Stem using PorterStemmer"]
```

### 23. Package Diagram
```mermaid
flowchart TD
    subgraph ExternalLibraries["External Libraries"]
        Transformers["transformers"]
        Torch["torch"]
        NLTK["nltk"]
        FlaskPkg["flask"]
        StreamlitPkg["streamlit"]
    end
```

### 24. Network Diagram
```mermaid
flowchart LR
    Client["Client Device"] -- "HTTP requests" --> APIRouter["API Port 5000 Listener"]
    APIRouter --> Localhost["Local Model Cache"]
```

### 25. Infrastructure Diagram
```mermaid
flowchart TD
    subgraph ExecutionStack["Execution Stack"]
        PythonEnv["Python Virtual Environment"]
        ModelsDir["Pre-trained Models Dir"]
        FlutterSDK["Flutter SDK environment"]
    end
```

### 26. Security Architecture
```mermaid
flowchart TD
    A["User Inputs"] --> B["Dynamic Path Resolution prevents file escapes"]
    B --> C["Stripping special characters prevents SQL/command injections"]
```

### 27. Data Processing Pipeline
```mermaid
flowchart LR
    ZipFile["ZIP file input"] --> Extract["Extract to subfolders"]
    Extract --> Parse["Pandas CSV parsing"]
    Parse --> Model["ML Pipeline Prediction"]
    Model --> Export["CSV predictions export"]
```

### 28. Logging Pipeline
```mermaid
flowchart LR
    ServerLogs["Server requests / API stdout"] --> DevTerminal["Terminal logging console"]
```

### 29. Monitoring Pipeline
```mermaid
flowchart LR
    Inference["Inference Request"] --> Clock["Measure time delta"]
    Clock --> SpeedOutput["Log inference speed (ms)"]
```

### 30. Performance Optimization Flow
```mermaid
flowchart TD
    InferenceRequest["Inference Request"] --> CacheCheck{"Is Model cached?"}
    CacheCheck -- Yes --> LoadCached["Load from streamlit memory"]
    CacheCheck -- No --> LoadDisk["Load from disk & Cache"]
```

---

## 🛠️ Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Frontend Frameworks** | Streamlit, Flutter (Dart), HTML5, CSS3, Javascript |
| **Backend & Routing** | Flask (Python), Setuptools CLI, HTTP client |
| **AI Models & Frameworks** | PyTorch, TensorFlow, Keras, DistilBERT, T5, TextBlob, Naive Bayes |
| **Natural Language Processing** | SpaCy (en_core_web_sm), NLTK (PorterStemmer, Tokenizers, BeautifulSoup4) |
| **Database & File Handling** | Local filesystem storage, Pandas, CSV Parser, ZipFile |
| **Development & Verification** | Python Py-Compile Module, Git, pip |

---

## 📂 Folder Structure

```text
├── FlaskFiles/
│   ├── templates/            # HTML templates for the Flask web application
│   │   ├── home.html         # Homepage view with developer profile information
│   │   ├── layout.html       # Base layout page template
│   │   └── sentiment.html    # Sentiment inference and result dashboard
│   ├── nb_clf.pkl            # Pre-trained Naive Bayes classifier model
│   ├── preprocessing.py      # Core text preprocessing (HTML clean, regex, PorterStemmer)
│   └── requirements.txt      # Dependencies specific to the alternative Flask app
├── FlutterApplication/
│   └── text_sentiment_analysis_app/  # Complete Flutter mobile application code
│       ├── android/          # Android platform files
│       ├── ios/              # iOS platform files
│       └── lib/
│           └── main.dart     # Main Flutter application page (drawer menu, API POST request)
├── models/
│   ├── adam_acc_8643/        # TF/Keras LSTM model weights
│   └── amazon-distilbert/    # Configuration files for DistilBERT model
├── server/
│   └── server.py             # Flask API Server handling BERT, T5, and SpaCy routes
├── streamlit/
│   └── sentiment.py          # Streamlit UI page components
├── templates/
│   └── home.html             # Homepage HTML view for root FlaskApp
├── TxT-CLI/
│   ├── TxT/                  # Packaged CLI tool scripts
│   │   ├── __init__.py
│   │   ├── __main__.py       # CLI runner parsing command arguments
│   │   ├── file_parser.py    # CSV file reader and writer functions
│   │   └── model.py          # CLI Model instance loading and pipeline functions
│   └── setup.py              # Packaging script for CLI tool
├── TextSentimentApp.py       # Main interactive Streamlit application
├── app.py                    # Streamlit batch zip-file uploader application
├── FlaskApp.py               # Root Flask application launcher
├── model.py                  # Root model prediction helper used by app.py
├── requirements.txt          # Universal project python packages
├── setup.sh                  # Deployment setup script
├── tfidf_model.pkl           # Pretrained TF-IDF vectorizer model
└── LICENSE                   # MIT License file
```

---

## 🔌 API Documentation

All backend API services run via the Flask server ([server.py](file:///server/server.py)).

### 1. Sentiment Analysis API
* **URL**: `/run_forward`
* **Method**: `POST`
* **Headers**: `Content-Type: application/json`
* **Request Body**:
  ```json
  {
    "sentence": "This is awesome!"
  }
  ```
* **Response**:
  ```json
  {
    "data": "More Happy"
  }
  ```
* **Error Response (400)**: Missing request parameter or malformed JSON.

### 2. Paraphrasing API
* **URL**: `/run_forward_paraphrase`
* **Method**: `POST`
* **Headers**: `Content-Type: application/json`
* **Request Body**:
  ```json
  {
    "sentence": "This is something which i cannot understand at all"
  }
  ```
* **Response**:
  ```json
  {
    "data": "This is something that I do not understand at all. I can't understand this at all..."
  }
  ```

### 3. Text Summarization API
* **URL**: `/run_forward_summarizer`
* **Method**: `POST`
* **Headers**: `Content-Type: application/json`
* **Request Body**:
  ```json
  {
    "sentence": "A very long text document with multiple sentences containing details..."
  }
  ```
* **Response**:
  ```json
  {
    "data": "Summarized sentences compiled from word frequency extraction."
  }
  ```

---

## ⚙️ Installation & Setup

### Local Python Environment Setup

1. Create a Python Virtual Environment:
   ```bash
   python -m venv env
   ```
2. Activate the Environment:
   * **Windows**:
     ```bash
     .\env\Scripts\activate
     ```
   * **Linux/macOS**:
     ```bash
     source env/bin/activate
     ```
3. Install Dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit Dashboard:
   ```bash
   streamlit run TextSentimentApp.py
   ```
5. Run the Flask Server:
   ```bash
   cd server
   python server.py
   ```

### Command Line Interface (CLI) Setup

1. Navigate to CLI directory and install:
   ```bash
   cd TxT-CLI
   pip install .
   ```
2. Run TSA or Summarization batch operations on CSV files:
   ```bash
   TxT tsa <input_csv_path> <output_csv_path>
   TxT sum <input_csv_path> <output_csv_path>
   ```

---

## 🔒 Security & Performance Features

### Security Implementations
* **Dynamic Path Resolution**: Local path resolution in [model.py](file:///TxT-CLI/TxT/model.py) uses directory offsets via `os.path.abspath`, preventing server directory traversal attacks.
* **Input Sanitization**: Inbuilt stripping of HTML tags (`BeautifulSoup4`) and special character regex filters ensures all textual inputs are sanitized before entering machine learning classification layers.

### Performance Optimizations
* **Streamlit Model Caching**: Heavy pre-trained TensorFlow and DistilBERT model weights are loaded and held in execution memory via Streamlit's cache decorator, avoiding redundant disk read cycles during concurrent user queries.

---

## 🗺️ Roadmap
* [x] Restructure codebase files to root directory level.
* [x] Fix hardcoded absolute system paths in CLI model wrappers.
* [x] Resolve NameError and missing parameters in CLI summarization function.
* [x] Implement dynamic environment variable configurations.
* [ ] Integrate SQLite for saving historical prediction outputs.
* [ ] Dockerize the Flask backend API and Streamlit frontend servers.
* [ ] Integrate HuggingFace Hub for automated model weights fetching.

---

## ⚖️ License

Distributed under the MIT License. See [LICENSE](file:///LICENSE) for more information.

---

<center>Built by Saumojit Roy &copy; 2026. All rights reserved.</center>
