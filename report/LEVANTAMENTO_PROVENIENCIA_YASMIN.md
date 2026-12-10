# Levantamento de proveniência das execuções originais (LLM-SR / OTFT-SR)

> **Instruções para o agente que vai executar este levantamento:**
>
> - **Objetivo:** recuperar informações das execuções feitas nesta máquina (host `pop-os`, usuário `ymws`) que não ficaram registradas nos logs. Elas serão usadas na Tabela II e na seção de Limitações do paper *"Symbolic Regression via Large Language Models for Organic Thin-Film Transistor Modeling"*.
> - **Somente leitura.** Não altere, mova ou apague arquivos e não rode experimentos. Não reinicie servidores. Pode ler arquivos, históricos de shell e metadados, e rodar comandos de inspeção (`nvidia-smi`, `pip freeze`, `sha256sum`, `git log`, `ls`, `grep`).
> - **Não invente valores.** Quando algo não puder ser comprovado, escreva `não registrado`. Se o valor for deduzido (por exemplo, a partir de um comando no histórico, sem confirmação direta), marque `inferido` e cite a fonte: arquivo, linha ou comando.
> - **Privacidade.** Não inclua no relatório tokens, chaves de API, senhas nem o conteúdo integral do histórico de shell; copie apenas as linhas relevantes. Não envie nada para serviços externos.
> - **Entrega:** gere o arquivo `RELATORIO_PROVENIENCIA.md` com as seções da parte **Formato do relatório** (no fim deste documento), preenchidas, e o anexo `ambiente_pip_freeze.txt`.
> - Antes de gravar, mostre o relatório à Yasmin para revisão.

---

## Contexto

- Repositórios: `LLM-SR` (fork em `yasmws/LLM-SR`) e `OTFT-SR` (`yasmws/OTFT-SR`). O workspace original ficava em `/home/ymws/Documentos/llm-sr/` (caminho registrado nos `curve_split_manifest.json`).
- O cliente LLM do LLM-SR (`llmsr/sampler.py`) chama um servidor local no protocolo próprio de `llm_engine/engine.py` (`http://127.0.0.1:5000/completions`) e envia `temperature=null`. O código do servidor declara como padrão o `Mixtral-8x7B-Instruct-v0.1`, com T=0.8, top-p 0.9, top-k 30 e 512 tokens novos, além de 4 bits se `--quantization`. **Não se sabe** o que foi de fato carregado e aplicado.
- Execuções em questão:
  - **Benchmarks:** as pastas `logs/` do LLM-SR (`oscillator1_*`, `oscillator2_*`, `bactgrow_*`, `stressstrain_*`, `oscillator1_qwen25`).
  - **p-OTFT:** `logs/synthetic_org1_notebook`, `logs/org2_synthetic_notebook`, `logs/org3_synthetic_notebook` e `logs/org4_synthetic_notebook` no OTFT-SR. No paper elas aparecem como "LLM-SR (original run)".
  - **Baselines p-OTFT:** PySR, gplearn e DEAP (`results/*_curves/selected_equations.txt`).
  - **Tabela IV:** `notebooks/tabela1_resultados_experimentos.ipynb`.

---

## Itens a levantar

### 1. Modelo de linguagem
1.1. Nome exato e versão do modelo carregado, e o valor de `--model_path` ou equivalente.
1.2. Identificação do arquivo ou revisão: `sha256sum` dos pesos ou o commit/revisão do Hugging Face (ver `~/.cache/huggingface/hub/models--*/refs/main` e `snapshots/`).
1.3. Se `--quantization` (4 bits) foi usado e com qual biblioteca/versão (bitsandbytes, AWQ, GGUF etc.).
1.4. Mapa **pasta de log → modelo**. Verificar se todas as pastas usaram o mesmo modelo. Para `oscillator1_qwen25`, informar o modelo e confirmar que foi só um piloto.

### 2. Servidor e geração
2.1. Comando exato de inicialização do servidor (`engine.py`, vLLM, llama.cpp, Ollama ou outro), com todos os argumentos.
2.2. Temperatura, top-p, top-k, max tokens e repetition penalty efetivamente aplicados. Se o servidor usou os padrões do código, confirmar quais e onde estão definidos (arquivo e linha).
2.3. Versões de `torch`, `transformers` e `accelerate`, e de `bitsandbytes` se usado, no ambiente do servidor.
2.4. Se houve alterações locais não commitadas em `llm_engine/engine.py`, `llmsr/sampler.py` ou `llmsr/config.py` na época (`git status` e `git diff` nos clones locais; `git stash list`).

### 3. Hardware e ambiente
3.1. GPU (modelo e memória), driver e CUDA (`nvidia-smi`).
3.2. CPU (`lscpu | grep "Model name"`) e RAM (`free -g`).
3.3. Versões de Python, numpy, scipy, pandas e scikit-learn do ambiente usado nas execuções e no notebook. Gerar `pip freeze > ambiente_pip_freeze.txt` (ou `conda list`) no ambiente correto e informar o nome do env.
3.4. Datas aproximadas de cada bloco de execuções. Usar o mtime das pastas e dos `samples_*.json` (`ls -la --time-style=full-iso`) e os eventos do TensorBoard, se existirem.

### 4. Configuração das execuções
4.1. **Runners p-OTFT:** confirmar que as quatro execuções `*_notebook` usaram `run_synthetic_experiment.py` e `run_synthetic_org{2,3,4}.py` como estão no repositório (commit?), **sem RAG**, com seed 7, 100 amostras e `MAX_NPARAMS=12`. Se foram disparadas por notebook, indicar qual notebook e qual célula.
4.2. **Orçamento pedido por pasta de benchmark,** em especial nas pastas sem sufixo de orçamento (`oscillator1_mistral_rag`, `oscillator1_mistral_sem_rag`, `oscillator2_mistral_rag`, `oscillator2_mistral_sem_rag`, `bactgrow_mistral_rag`, `bactgrow_mistral_sem_rag`, `stressstrain_mistral_rag`, `stressstrain_mistral_sem_rag`): o orçamento foi 1K, 10K ou a execução foi interrompida? Checar os `--max_samples` no histórico.
4.3. A pasta `oscillator1_mistral_10k_rag` tem só 1 amostra: foi interrompida? Por quê?
4.4. A pasta `oscillator1_mistral_seed7_rag` (10.001 amostras, com RAG) usou o mesmo modelo e servidor das demais?
4.5. **Baselines:** versões de PySR (e Julia), gplearn e DEAP. Informar também hiperparâmetros (operadores, população, gerações, iterações), seeds e o script ou notebook exato que gerou `selected_equations.txt` e `model_specifications.json`.

### 5. Notebook da Tabela IV
5.1. Versões de numpy e scipy com que `tabela1_resultados_experimentos.ipynb` foi executado, e a data da última execução.
5.2. Se o notebook executado difere do que está no repositório (`git diff` no clone local). Isso importa porque o refit BFGS de `bactgrow_mistral_10k_sem_rag` dá 0,277/27,2 no notebook e 0,680/5614 em outro ambiente.

### 6. Dados sintéticos e publicação
6.1. Versão/commit do simulador `Model_OTFT` e o script ou comando que gerou `synthetic_inference_runs/Org1..Org4`.
6.2. **Pergunta para a Yasmin, não para o agente:** ela autoriza tornar públicos os dados sintéticos e os logs (o README do OTFT-SR diz "todos os direitos reservados"), para citar um link persistente e um DOI (Zenodo) no paper? Há alguma restrição de licença?

---

## Onde procurar (sugestões de comandos, somente leitura)

```bash
# histórico de comandos relevantes (copiar só as linhas úteis)
grep -nE "engine\.py|model_path|quantization|max_samples|use_rag|vllm|llama|ollama|run_synthetic|main\.py" \
  ~/.bash_history ~/.zsh_history 2>/dev/null

# modelos baixados
ls -la ~/.cache/huggingface/hub/ 2>/dev/null
find / -xdev \( -name "*.gguf" -o -name "*.safetensors" \) -size +1G 2>/dev/null | head

# hardware
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi | head -5
lscpu | grep "Model name"; free -g

# ambiente
conda env list 2>/dev/null; python -V; pip freeze > ambiente_pip_freeze.txt

# estado dos repositórios locais
cd <clone>/LLM-SR && git log -1 --format="%H %ci" && git status --short && git stash list
cd <clone>/OTFT-SR && git log -1 --format="%H %ci" && git status --short

# datas das execuções
ls -la --time-style=full-iso <clone>/LLM-SR/logs/ <clone>/OTFT-SR/logs/
```

---

## Formato do relatório (`RELATORIO_PROVENIENCIA.md`)

Para cada item, use `valor` + `fonte` + `status` (`confirmado`, `inferido` ou `não registrado`).

```markdown
# Relatório de proveniência — execuções originais

## 1. Modelo
| Pasta(s) de log | Modelo (nome/versão) | Arquivo/revisão (hash) | Quantização | Status | Fonte |
|---|---|---|---|---|---|

## 2. Servidor e geração
- Comando de inicialização: ...
- T / top-p / top-k / max tokens / repetition penalty: ...
- Versões torch/transformers/accelerate/bitsandbytes: ...
- Alterações locais não commitadas: ...

## 3. Hardware e ambiente
- GPU / driver / CUDA: ...
- CPU / RAM: ...
- Python e bibliotecas (env: ...): ... (ver ambiente_pip_freeze.txt)
- Datas das execuções: ...

## 4. Configuração
- Runners p-OTFT (RAG, seed, amostras, MAX_NPARAMS, commit): ...
| Pasta de benchmark | Orçamento pedido | Concluída? | Status | Fonte |
|---|---|---|---|---|
- oscillator1_mistral_10k_rag: ...
- Baselines (versões, hiperparâmetros, seeds, script): ...

## 5. Notebook da Tabela IV
- Versões numpy/scipy, data, diferenças em relação ao repositório: ...

## 6. Dados e publicação
- Commit/versão do Model_OTFT e script de geração: ...
- Autorização para publicação (resposta da Yasmin): ...

## Pendências
- Itens que não puderam ser recuperados e o motivo.
```
