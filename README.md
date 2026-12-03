# Welcome to the NASA RAG Chat AI Agent

It is a Retrieval-Augmented Generation (RAG) system with real-time evaluation capabilities. 

## 💬 Example Questions

**Question:** What happened when Apollo 11 landed on the Moon?

**Answer by Agent:**
When Apollo 11 landed on the Moon, the mission accomplished the primary objective of the Apollo Program: to land two men on the lunar surface and return them safely to Earth. Astronauts Neil A. Armstrong and Edwin E. Aldrin, Jr. landed on the Moon, while Michael Collins remained in orbit in the Command Module. During this first lunar landing, the crew deployed three basic experiment packages, collected lunar material samples, and took surface photographs. The mission marked the fulfillment of the national goal to land men on the Moon and return them safely before the end of the decade (Source 1, Source 2, Source 3).

---

**Question:** What went wrong? *(Mission focus: Apollo 13)*

**Answer by Agent:**
The Apollo 13 mission encountered a critical failure when the crew first reported an undervoltage alarm on the command module's main bus. This was the initial indication that something was wrong. Subsequently, the pressure rapidly dropped in the service module's liquid oxygen tank number 2, and fuel cells 1 and 3 failed shortly thereafter. Due to these failures, the mission team decided to abort the lunar landing and instead continue with a lunar fly-by deep space abort mission (Source 1).

In summary, the primary problem was the failure of the service module's oxygen tank number 2 and the subsequent failure of fuel cells, leading to loss of power and the need to abort the lunar landing (Sources 1, 3).

<img width="575" height="318" alt="image" src="https://github.com/user-attachments/assets/e1dfa4c2-6242-438f-bd4c-abc5b1998f70" />



## 🎯 Learning Objectives

- Build document embedding pipelines with ChromaDB and OpenAI
- Implement RAG retrieval systems with semantic search
- Create LLM client integrations with conversation management
- Develop real-time evaluation systems using RAGAS metrics
- Build interactive chat interfaces with Streamlit
- Handle error scenarios and edge cases in production systems

## 📁 Project Structure

```
/
├── chat.py                 # Main Streamlit chat application
├── embedding_pipeline.py   # ChromaDB embedding pipeline
├── llm_client.py           # OpenAI LLM client wrapper 
├── rag_client.py           # RAG system client
├── ragas_evaluator.py      # RAGAS evaluation metrics
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- OpenAI API key
- Basic understanding of Python, APIs, and vector databases
- Familiarity with machine learning concepts


### RAGAS 0.4.3 — VertexAI Import Compatibility Fix

#### Issue

```bash
python -W ignore -c "import ragas; print('RAGAS:', ragas.__version__)"
```

RAGAS `0.4.3` imports `ChatVertexAI` and `VertexAI` from the older `langchain-community` package paths.

With newer LangChain versions, these integrations are provided by `langchain-google-vertexai`, causing:

```text
ImportError: cannot import name 'ChatVertexAI'
```

#### Fix

Update the imports in RAGAS's `llms/base.py`. In the terminal you will use for the next steps, store its path

```bash
RAGAS_BASE=$(python -c "import importlib.util, os; print(os.path.join(os.path.dirname(importlib.util.find_spec('ragas').origin), 'llms', 'base.py'))")
echo "$RAGAS_BASE"
```

Replace:

```python
from langchain_community.chat_models.vertexai import ChatVertexAI
from langchain_community.llms import VertexAI
```

with:

```python
from langchain_google_vertexai import ChatVertexAI
from langchain_google_vertexai import VertexAI
```

Using `sed`:

```bash
sed -i 's/from langchain_community.chat_models.vertexai import ChatVertexAI/from langchain_google_vertexai import ChatVertexAI/' "$RAGAS_BASE"

sed -i 's/from langchain_community.llms import VertexAI/from langchain_google_vertexai import VertexAI/' "$RAGAS_BASE"
```

#### Verification

Verify that the imports were updated:

```bash
grep -n "VertexAI" "$RAGAS_BASE"
```

Expected:

```text
12:from langchain_google_vertexai import ChatVertexAI
13:from langchain_google_vertexai import VertexAI
43:    ChatVertexAI,
44:    VertexAI,
```

Verify the VertexAI integration:

```bash
python -c "from langchain_google_vertexai import ChatVertexAI; print('Vertex import OK')"
```

Finally, verify RAGAS:

```bash
python -W ignore -c "import ragas; print('RAGAS:', ragas.__version__)"
```

Expected:

```text
RAGAS: 0.4.3
```

> **Note:** This modifies the installed RAGAS package under `/opt/venv`. The change may need to be reapplied if the virtual environment or RAGAS package is reinstalled or upgraded.

![RAGAS package fix](fix_ragas.png)

## 📚 Learning Path

This project follows a structured learning approach where each file contains TODO comments guiding you through the implementation. Complete the files in this recommended order:

### **Phase 1: Core Infrastructure**

#### 1. **LLM Client (`llm_client.py`)** - *Estimated Time: 2-3 hours*
**What you'll learn:**
- OpenAI Chat Completions API integration
- System prompt engineering for domain expertise
- Conversation history management
- Context integration strategies
- Model parameter tuning (temperature, max_tokens)

**Key TODOs:**
- Define system prompt for NASA expertise
- Set context in messages
- Add chat history management
- Create OpenAI Client
- Send request to OpenAI and return response

#### 2. **RAG Client (`rag_client.py`)** - *Estimated Time: 3-4 hours*
**What you'll learn:**
- ChromaDB backend discovery and connection
- Semantic search with metadata filtering
- Document retrieval optimization
- Context formatting for LLM consumption

**Key TODOs:**
- Discover available ChromaDB collections
- Initialize RAG system with database connections
- Implement document retrieval with optional filtering
- Format retrieved documents into structured context

#### 3. **Embedding Pipeline (`embedding_pipeline.py`)** - *Estimated Time: 6-8 hours*
**What you'll learn:**
- Document processing and text chunking strategies
- OpenAI embeddings generation
- ChromaDB collection management
- Metadata extraction and organization
- Batch processing and error handling
- Command-line interface development

**Key TODOs:**
- Initialize OpenAI client and ChromaDB
- Implement intelligent text chunking with overlap
- Create document management methods
- Build metadata extraction from file paths
- Implement batch document processing
- Create command-line interface

### **Phase 2: Evaluation and Interface**

#### 4. **RAGAS Evaluator (`ragas_evaluator.py`)** - *Estimated Time: 2-3 hours*
**What you'll learn:**
- Response quality evaluation metrics
- RAGAS framework integration
- Multi-dimensional assessment (relevancy, faithfulness, precision)
- Evaluation data structure management

**Key TODOs:**
- Create evaluator LLM and embeddings
- Define evaluation metrics instances
- Evaluate responses using multiple metrics
- Return comprehensive evaluation results

#### 5. **Chat Application (`chat.py`)** - *Estimated Time: 4-5 hours*
**What you'll learn:**
- Streamlit web application development
- Real-time evaluation integration
- User interface design for RAG systems
- Session state management
- Configuration and settings management

**Key TODOs:**
- Integrate all components (RAG, LLM, evaluation)
- Build interactive chat interface
- Implement real-time quality metrics display
- Handle user configuration and backend selection

## 🛠️ Implementation Guidelines

### **TODO-Based Learning Approach**
Each file contains strategically placed TODO comments that guide you through:
1. **Understanding the purpose** of each function/method
2. **Implementing core logic** step by step
3. **Handling edge cases** and error scenarios
4. **Integrating components** effectively

### **Code Quality Standards**
- Follow Python PEP 8 style guidelines
- Add comprehensive error handling
- Include informative logging statements
- Write clear docstrings for all functions
- Use type hints for better code clarity

### **Testing Strategy**
- Test each component individually before integration
- Use small datasets for initial testing
- Verify API connections before processing large batches
- Test edge cases (empty files, network errors, invalid inputs)

## 📊 Data Requirements

### **Expected Data Structure**
The system expects NASA document data organized in folders:
```
data_text/
├── apollo11/           # Apollo 11 mission documents
│   ├── *.txt          # Text files with mission data
├── apollo13/           # Apollo 13 mission documents
│   ├── *.txt          # Text files with mission data
└── challenger/         # Challenger mission documents
    ├── *.txt          # Text files with mission data
```

### **Supported Document Types**
- Plain text files (.txt)
- Mission transcripts
- Technical documents
- Audio transcriptions
- Flight plans and procedures

## Testing Implementation

### **Component Testing**

1. **Test LLM Client**:
   ```python
   from llm_client import generate_response
   response = generate_response(api_key, "What was Apollo 11?", "", [])
   print(response)
   ```

2. **Test RAG Client**:
   ```python
   from rag_client import discover_chroma_backends
   backends = discover_chroma_backends()
   print(backends)
   ```

3. **Test Embedding Pipeline**:
   ```bash
   python embedding_pipeline.py --openai-key YOUR_KEY --stats-only
   ```

4. **Test Evaluation**:
   ```python
   from ragas_evaluator import evaluate_response_quality
   scores = evaluate_response_quality("question", "answer", ["context"])
   print(scores)
   ```

### **Integration Testing**

1. **Run the complete pipeline**:
   ```bash
   # Process documents
   python embedding_pipeline.py --openai-key YOUR_KEY --data-path ./data_text
   
   # Launch chat interface
   streamlit run chat.py
   ```

## 🎓 Learning Checkpoints

### **Checkpoint 1: Basic Functionality**
- [ ] LLM client generates responses
- [ ] RAG client discovers ChromaDB backends
- [ ] Embedding pipeline processes sample files
- [ ] Evaluation system calculates basic metrics

### **Checkpoint 2: Integration**
- [ ] Components work together seamlessly
- [ ] Chat interface loads and responds to queries
- [ ] Real-time evaluation displays metrics
- [ ] Error handling works correctly

### **Checkpoint 3: Advanced Features**
- [ ] Mission-specific filtering works
- [ ] Conversation history is maintained
- [ ] Batch processing handles large datasets
- [ ] Performance is acceptable for interactive use

## 🚨 Common Challenges and Solutions

### **API Integration Issues**
- **Problem**: OpenAI API key errors
- **Solution**: Verify key is set correctly and has sufficient credits

### **ChromaDB Connection Issues**
- **Problem**: Collection not found errors
- **Solution**: Run embedding pipeline first to create collections

### **Memory and Performance Issues**
- **Problem**: Out of memory during processing
- **Solution**: Reduce batch sizes and chunk sizes

### **Evaluation Errors**
- **Problem**: RAGAS evaluation fails
- **Solution**: Ensure all dependencies are installed and contexts are properly formatted

## 📈 Success Metrics

Your implementation is successful when:
1. **Functionality**: All components work individually and together
2. **User Experience**: Chat interface is responsive and intuitive
3. **Quality**: Responses are relevant and well-sourced
4. **Evaluation**: Metrics provide meaningful quality assessment
5. **Robustness**: System handles errors gracefully
6. **Performance**: Response times are acceptable for interactive use

## 🔧 Configuration Options

### **Embedding Pipeline**
- Chunk size and overlap settings
- Batch processing parameters
- Update modes for existing documents
- Embedding model selection

### **LLM Client**
- Model selection (gpt-4.1-mini, gpt-4.1, gpt-4o)
- Temperature and creativity settings
- Maximum token limits
- Conversation history length

### **RAG System**
- Number of documents to retrieve
- Mission-specific filtering options
- Similarity thresholds

### **Evaluation System**
- Metric selection and weighting
- Evaluation frequency settings
- Display preferences

## 🏆 Extension Opportunities

Once you complete the basic implementation, consider these enhancements:

1. **Advanced Retrieval**: Implement hybrid search (semantic + keyword)
2. **Multi-modal Support**: Add support for images and audio
3. **Performance Optimization**: Add caching and parallel processing
4. **Advanced Evaluation**: Implement custom metrics for domain-specific quality
5. **Deployment**: Containerize and deploy to cloud platforms
6. **Monitoring**: Add comprehensive logging and monitoring
7. **Security**: Implement authentication and rate limiting

## 📚 Learning Resources

- [ChromaDB Documentation](https://docs.trychroma.com/)
- [OpenAI API Documentation](https://platform.openai.com/docs)
- [RAGAS Documentation](https://docs.ragas.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [RAG System Design Patterns](https://python.langchain.com/docs/use_cases/question_answering/)

## 🤝 Getting Help

If you encounter issues:
1. Check the TODO comments for guidance
2. Review error messages carefully
3. Test components individually
4. Verify API keys and dependencies
5. Check data format and structure

## 📝 Submission Guidelines

When submitting your completed project:
1. Ensure all TODO items are implemented
2. Test the complete workflow end-to-end
3. Include a brief report on challenges faced and solutions found
4. Document any additional features or improvements you added
5. Provide sample queries and expected response

---

## Guide : How to Run

```bash
source /opt/venv/bin/activate
pip install -r requirements.txt
pip install sacrebleu rouge_score rapidfuzz       

export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://openai.vocareum.com/v1"  
export OPENAI_API_BASE="https://openai.vocareum.com/v1"

python embedding_pipeline.py --data-path ./data_text --chunk-size 500 --chunk-overlap 100
python embedding_pipeline.py --stats-only
streamlit run chat.py
python batch_evaluate.py --dataset evaluation_dataset.txt --use-mission-filter
```

## Implementation Summary

| File | What it does |
|---|---|
| `embedding_pipeline.py` | Chunks text to at most `--chunk-size` characters with exactly `--chunk-overlap` overlap, ending chunks at sentence boundaries where possible. Embeds in batches with `text-embedding-3-small`, stores chunks in ChromaDB with metadata (`source`, `file_path`, `mission`, `document_category`, `chunk_index`), supports `--update-mode skip/update/replace`, and `--stats-only` prints the collection size and counts per mission. Result: 12 files, 17,922 chunks. |
| `rag_client.py` | Embeds the question with OpenAI and runs a similarity search in ChromaDB with configurable top-k and an optional mission metadata filter. Builds one context string with `[Source N]` headers and skips duplicate snippets. |
| `llm_client.py` | NASA-expert system prompt: answer from the context, cite sources, say when the context is insufficient and label general knowledge. Keeps the last 10 turns of history (role and content only). |
| `ragas_evaluator.py` | Response Relevancy and Faithfulness on every answer; BLEU, ROUGE and Non-LLM Context Precision when a reference is available. Invalid input returns `{"error": ...}` instead of crashing. |
| `chat.py` | Streamlit chat with live scores, plus a **Mission focus** filter and a **Sources** panel. |
| `batch_evaluate.py` + `evaluation_dataset.txt` | 8 test questions (overview, emergency, disaster analysis, crew, technical, timeline) run end to end, with per-question and aggregate results saved to `evaluation_results/`. |

## Evaluation Results

Batch run: `--use-mission-filter`, top-k = 3, gpt-4.1-mini, 8 questions.

| Metric | Mean | Median | Min | Max |
|---|---|---|---|---|
| Faithfulness | 0.820 | 0.817 | 0.571 | 1.000 |
| Response Relevancy | 0.798 | 0.904 | 0.000 | 1.000 |
| ROUGE-L | 0.230 | 0.192 | 0.117 | 0.490 |
| BLEU | 0.115 | 0.109 | 0.034 | 0.224 |
| Context Precision (non-LLM) | 0.042 | 0.000 | 0.000 | 0.333 |


**Per-question results**

| ID | Category | Mission | Relevancy | Faithfulness | BLEU | ROUGE-L | Context Precision |
|---|---|---|---|---|---|---|---|
| Q1 | overview | Apollo 11 | 0.914 | 1.000 | 0.051 | 0.139 | 0.000 |
| Q2 | technical | Apollo 11 | 0.991 | 0.850 | 0.048 | 0.221 | 0.000 |
| Q3 | emergency | Apollo 13 | 0.000 | 0.769 | 0.034 | 0.117 | 0.000 |
| Q4 | technical | Apollo 13 | 0.884 | 0.571 | 0.157 | 0.204 | 0.000 |
| Q5 | emergency | Apollo 13 | 0.907 | 0.733 | 0.150 | 0.179 | 0.000 |
| Q6 | crew | Challenger | 1.000 | 0.800 | 0.224 | 0.337 | 0.000 |
| Q7 | disaster_analysis | Challenger | 0.784 | 1.000 | 0.068 | 0.149 | 0.000 |
| Q8 | timeline | Challenger | 0.901 | 0.833 | 0.186 | 0.490 | 0.333 |

**Mean by category**

| Category | Questions | Relevancy | Faithfulness |
|---|---|---|---|
| crew | 1 | 1.000 | 0.800 |
| disaster_analysis | 1 | 0.784 | 1.000 |
| emergency | 2 | 0.454 | 0.751 |
| overview | 1 | 0.914 | 1.000 |
| technical | 2 | 0.938 | 0.711 |
| timeline | 1 | 0.901 | 0.833 |

Full answers and scores are saved in `evaluation_results/batch_results_20261201_170718.json` (and `.csv`).
**Interpretation**
* **Answers are well grounded.** 
Mean faithfulness is 0.82, and the Apollo 11 landing and Challenger commentary answers reached 1.00.
* **Relevancy is high except where the model hedged.** Seven of eight questions scored 0.78–1.00. Q3 scored 0, because RAGAS gives 0 to answers it judges noncommittal (for example "the context does not contain…"). The same happened in the chat for "What is NASA?" (relevancy 0.000, faithfulness 0.625), where the model correctly said the archives contain no definition. We chose honesty over the metric, as the rubric requires indicating uncertainty.
* **Faithfulness catches real mistakes.** In the chat, the Challenger crew answer scored relevancy 1.000 but faithfulness 0.714. Checking the source showed the model had swapped Greg Jarvis's role (payload specialist) with Christa McAuliffe's (teacher and space participant).
* **BLEU and ROUGE are low by design.** They count exact word overlap with the reference answer, so correct answers worded differently score low.
* **Non-LLM Context Precision is strict.** It compares retrieved chunks with the reference excerpts by character similarity with a 0.5 threshold. Retrieval often found related passages from other documents (such as PAO commentary instead of the technical transcript), which supported the answer (as faithfulness shows) but didn't match the reference text closely enough. An LLM-based context precision metric would be a better measure here.
* **Vague questions lower relevancy.** "What went wrong?" with the Apollo 13 filter gave a correct, cited answer but only 0.370 relevancy, because the question itself doesn't mention Apollo 13.
* **The mission filter works.** The same question returned only Apollo 13 sources with Apollo 13 selected, and only Challenger sources with Challenger selected.

## Challenges and Solutions

* **RAGAS 0.4.3 import error:** fixed with the VertexAI import patch. A workspace reset undoes it, so after a restart reinstall with `pip install -r requirements.txt` and reapply the patch.
* **Missing metric packages:** BLEU, ROUGE and precision need `sacrebleu`, `rouge_score` and `rapidfuzz`.
* **Udacity `voc-` keys returned 401:** fixed by pointing requests at Vocareum with `OPENAI_BASE_URL`, plus `OPENAI_API_BASE` for the LangChain models RAGAS uses.
* **ChromaDB embedding mismatch:** a reopened collection can fall back to ChromaDB's default 384-dimension model, so questions are embedded with OpenAI and queried by vector.
* **Exact overlap versus sentence boundaries:** each chunk's end moves back to a sentence boundary (never exceeding `chunk_size`), and the next chunk starts exactly `chunk_overlap` characters earlier.
* **Speed and cost:** embedding in batches of 50 cut about 18,000 API calls to about 360. Rerunning with `--update-mode skip` costs nothing.
* **OCR noise:** the transcripts contain OCR errors and phonetic spellings ("Scobie", "Resnick"). The prompt asks the model to point out garbled text rather than guess.

## Sample Questions and Expected Answers

See `evaluation_dataset.txt`: 8 questions, each with an expected answer and the transcript excerpt that supports it.
