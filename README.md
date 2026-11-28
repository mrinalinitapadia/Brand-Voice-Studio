# Brand Voice Studio
### Brand-Voice-Aware Marketing Copy Generation using Conditional GPT-2

## Project Overview

Brand Voice Studio is a research prototype designed to generate marketing copy while incorporating brand-specific voice characteristics.

The project explores an improved GPT-2 architecture that conditions text generation on brand-voice information, including tone, personality, category and voice guidelines.

The system accepts a campaign brief and brand-voice preferences and generates multiple marketing copy variations through a Streamlit interface.

## Project Objectives

- Study Transformer, GAN, VAE and Diffusion architectures.
- Identify limitations in conventional GPT-2 text generation.
- Develop a brand-voice-conditioned GPT-2 architecture.
- Compare baseline GPT-2 and Conditional GPT-2.
- Evaluate generated outputs using quantitative metrics.
- Deploy the model through a Streamlit application.

## Proposed Architecture

The proposed Conditional GPT-2 architecture uses a brand-voice representation generated through token embeddings, masked mean pooling and a trainable voice projection layer.

The resulting voice prefix is concatenated with campaign prompt embeddings before text generation.

## Project Phases

1. **Phase 1 – Comparative Study:** Analysis of Transformer, GAN, VAE and Diffusion architectures.
2. **Phase 2 – Bottleneck Selection:** Identification of limitations in baseline GPT-2 and proposal of a conditioning mechanism.
3. **Phase 3 – Implementation and Benchmarking:** Training and evaluation of baseline and conditional GPT-2 models.
4. **Phase 4 – Real-World Deployment:** Development of the Brand Voice Studio Streamlit application.

## Evaluation Metrics

The models are evaluated using:

- BLEU
- ROUGE-1, ROUGE-2 and ROUGE-L
- Distinct-1 and Distinct-2
- Self-BLEU
- Perplexity
- Inference latency

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- GPT-2
- Pandas and NumPy
- Google Colab with NVIDIA T4 GPU
- Streamlit

## Running the Application

Clone the repository:

```bash
git clone https://github.com/mrinalinitapadia/Brand-Voice-Studio.git
cd Brand-Voice-Studio
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Before running the application, obtain the trained Conditional GPT-2 model weights and place them in:

```text
conditional_gpt2/best/
```

The model weights are not included in this GitHub repository.

Start Streamlit:

```bash
streamlit run app.py
```

## Limitations

The project is an experimental research prototype. Generated outputs may contain irrelevant details, inconsistencies or deviations from the requested brand voice. Human review is necessary before using generated copy commercially.

## Author

**Mrinalini Tapadia**

Research Project – Brand Voice Studio