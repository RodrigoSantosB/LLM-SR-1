# Pipeline: rodadas maiores do LLM-SR nos p-OTFTs (1K e 10K amostras)

Este documento descreve como rodar o LLM-SR nos quatro dispositivos sintéticos (Org1–Org4) com
orçamentos maiores que as 100 amostras já reportadas no paper. Também explica como levar os
resultados para a cópia de trabalho do paper. **O padrão escolhido é 1K amostras, com e sem RAG,
4 Orgs × 2 modelos (16 execuções).** O 10K fica como opção.

Nada aqui sobrescreve as execuções existentes:

| O que existe | Onde | Situação |
|---|---|---|
| 16 execuções de 100 amostras (Qwen4/Mistral × RAG/sem RAG × Org1–4) | `OTFT-SR/logs/org{N}_{modelo}_{norag,rag}_s7/` | intocadas |
| Execuções originais (Yasmin) | `OTFT-SR/logs/*_notebook/` | intocadas |
| Paper da terceira fase, congelado | `LLM-SR/Symbolic_Regression_OverLeaf/` (commit `ab07ac0f`) | não é mais escrito pelos scripts |
| Cópia de trabalho do paper | `LLM-SR/Symbolic_Regression_OverLeaf_v2/` | destino padrão de `build_paper_assets.py` |
| Novas rodadas 1K / 10K | `OTFT-SR/logs/budget1k/` e `OTFT-SR/logs/budget10k/` | criadas ao rodar |

---

## 1. Escopo e tempo estimado

A estimativa vem do ritmo medido nas execuções de 100 amostras (RTX 4060 8 GB, i7-10700K, 30 GB
RAM, llama.cpp b13077). O Mistral foi medido com o LM Studio ocupando ~4,6 GB da GPU (`NGL=fit`).
Com o LM Studio fechado e o modelo inteiro na GPU (`NGL=99`), ele deve ficar bem mais rápido.

| Modelo | Variante | 100 amostras (medido) | 1K (estimado) | 10K (estimado) |
|---|---|---|---|---|
| Qwen4-35B-A3B (IQ4_XS) | sem RAG | ~20 min | ~3,3 h | ~33 h |
| Qwen4-35B-A3B (IQ4_XS) | RAG | ~22 min | ~3,6 h | ~36 h |
| Mistral-7B-Instruct-v0.3 (Q4_K_M) | sem RAG | ~17 min | ~2,8 h | ~28 h |
| Mistral-7B-Instruct-v0.3 (Q4_K_M) | RAG | ~36 min | ~6 h | ~60 h |

| Rodada | Execuções | Tempo total estimado |
|---|---|---|
| **1K, com e sem RAG, 4 Orgs × 2 modelos (padrão)** | 16 | ~45–63 h |
| 1K sem RAG, Qwen4, seeds 7/11/13 (opção para intervalos de confiança) | 12 | ~40 h |
| 10K sem RAG, 4 Orgs × 2 modelos | 8 | ~10 dias |

Espaço em disco: ~0,8 MB por execução de 100 amostras, ou seja, ~8 MB por execução de 1K e
~80 MB por execução de 10K.

## 2. Pré-requisitos

1. **Ambiente Python:** `/home/rodrigo/Desktop/Projeto Cleber/.venv` (Python 3.11, criado com `uv`).
2. **Layout do workspace:** `Projeto Cleber/{LLM-SR, OTFT-SR, Model_OTFT -> OTFT-SR/Model_OTFT}`.
   O symlink `Model_OTFT` é obrigatório, porque os runners chamam `build_splits()`.
3. **Modelos e servidores** (llama.cpp `llama-server`, API compatível com OpenAI na porta 8080):
   - `~/llm/qwen4.sh` → `Qwen4-35B-A3B-UD-IQ4_XS` (alias `qwen4-35b`)
   - `~/llm/mistral7b.sh` → `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf` (alias `mistral-7b-instruct-v0.3`)
4. **GPU livre:** feche o LM Studio e confira:
   ```bash
   nvidia-smi --query-gpu=memory.used,memory.total --format=csv   # uso perto de 0 MiB
   ```
5. **Porta 8080 livre:** o script recusa iniciar se já houver um servidor respondendo nela.

## 3. Comandos

Todos partem de `/home/rodrigo/Desktop/Projeto Cleber`. O script sobe o servidor do modelo, roda
as execuções pendentes em sequência e derruba o servidor no fim. Rode um modelo por vez.

### 3.1 Conferir antes (não sobe servidor, não cria pastas)
```bash
DRY_RUN=1 LOG_ROOT="$PWD/OTFT-SR/logs/budget1k" MAX_SAMPLES=1000 LLM-SR/report/run_llm_comparison.sh qwen4
DRY_RUN=1 LOG_ROOT="$PWD/OTFT-SR/logs/budget1k" MAX_SAMPLES=1000 LLM-SR/report/run_llm_comparison.sh mistral7b
```
Cada comando deve listar 8 diretórios em `OTFT-SR/logs/budget1k/`.

### 3.2 Rodada padrão: 1K, com e sem RAG, 16 execuções
```bash
cd "/home/rodrigo/Desktop/Projeto Cleber"
nohup bash -c '
  export LOG_ROOT="$PWD/OTFT-SR/logs/budget1k" MAX_SAMPLES=1000
  LLM-SR/report/run_llm_comparison.sh qwen4
  NGL=99 LLM-SR/report/run_llm_comparison.sh mistral7b
' > OTFT-SR/logs/budget1k_batch.log 2>&1 &
```
Para acompanhar numa sessão que sobrevive ao fechamento do terminal, use
`screen -S otft1k` (desanexar com `Ctrl-A D`, voltar com `screen -r otft1k`).
Com o LM Studio aberto, troque `NGL=99` por `NGL=fit`.

### 3.3 Opções
```bash
# Só um modelo, alguns Orgs ou só uma variante
ORGS="1 4" VARIANTS="norag" LOG_ROOT="$PWD/OTFT-SR/logs/budget1k" MAX_SAMPLES=1000 \
  LLM-SR/report/run_llm_comparison.sh qwen4

# Seeds extras (intervalos de confiança)
SEEDS="11 13" VARIANTS="norag" LOG_ROOT="$PWD/OTFT-SR/logs/budget1k" MAX_SAMPLES=1000 \
  LLM-SR/report/run_llm_comparison.sh qwen4

# 10K sem RAG (~10 dias para os dois modelos)
VARIANTS="norag" LOG_ROOT="$PWD/OTFT-SR/logs/budget10k" MAX_SAMPLES=10000 \
  LLM-SR/report/run_llm_comparison.sh qwen4
```

**Trava de segurança:** com `MAX_SAMPLES` > 100 e sem `LOG_ROOT`, o script recusa rodar (sai com
código 2). Assim, uma execução grande nunca cai na pasta das execuções de 100 amostras.

## 4. Saídas

Cada execução gera
`OTFT-SR/logs/budget1k/org{N}_{qwen4|mistral7b}_{norag|rag}_s{seed}/` com:

| Arquivo | Conteúdo |
|---|---|
| `samples/samples_*.json` | cada programa gerado, score (−MSE de treino), tempos de amostragem e avaliação |
| `run_manifest.json` | modelo, quantização, contexto, build do llama.cpp, T/top-p/top-k/max tokens, seed, hardware, versões, commits e status dos dois repositórios, resumo das chamadas |
| `llm_calls.jsonl` | cada requisição e resposta do LLM (latência, tokens, motivo de parada) |
| `rag_sources.json` | consulta arXiv e trechos recuperados (só nas variantes RAG) |
| `stdout.log` | saída do runner |

O log do servidor fica em `$LOG_ROOT/llama_server_<modelo>_<data>.log`.

## 5. Acompanhamento

```bash
L="/home/rodrigo/Desktop/Projeto Cleber/OTFT-SR/logs/budget1k"
tail -f "$L/../budget1k_batch.log"                                   # progresso geral
for d in "$L"/org*; do echo "$(basename "$d") $(ls "$d/samples" 2>/dev/null | wc -l)"; done
grep -h '"best_score"\|"status"' "$L"/org*/run_manifest.json        # ao fim de cada execução
```

## 6. Queda ou interrupção

O LLM-SR não retoma uma execução do meio. Ao rodar o mesmo comando de novo:
- execuções completas (≥ `MAX_SAMPLES` amostras) são puladas;
- uma execução incompleta é movida para `<dir>.incomplete-<data>` e refeita do zero.

Depois de conferir, apague as pastas `*.incomplete-*` para não levá-las ao repositório.
Uma queda custa no máximo uma execução: ~3–6 h no 1K, 28–60 h no 10K.

## 7. Depois de terminar: levar ao paper (cópia v2)

1. Gere tabelas e figuras. O destino padrão é a cópia de trabalho; a pasta original não é tocada.
   ```bash
   cd "/home/rodrigo/Desktop/Projeto Cleber/LLM-SR"
   ../.venv/bin/python report/build_paper_assets.py          # = --paper-dir Symbolic_Regression_OverLeaf_v2
   ```
   As execuções encontradas em `budget1k/` e `budget10k/` aparecem automaticamente:
   - linhas `LLM-SR (<modelo>, 1K, RAG|no RAG)` nas tabelas NMSE/RMSE (`tabs/tab_otft_{nmse,rmse}.tex`);
   - `tabs/tab_llm_comparison_1k.tex` (taxa de válidas, tempo, NMSE mediano, melhor por Org);
   - `images/results/fig_llm_convergence_1k.pdf` (convergência até 1.000 amostras).
2. No `Symbolic_Regression_OverLeaf_v2/terceira_fase.tex`, inclua a nova tabela e a figura (no molde
   da Tabela IX e da Fig. 7) e escreva o texto:
   - a busca continuou melhorando entre 100 e 1K?
   - o efeito do RAG mudou com 10× mais busca?
   - o limiar ajustado do Qwen4 continua perto do V_th0?
   - atualize a ameaça "uma execução por configuração", se houver seeds extras.
3. Compile a v2:
   ```bash
   cd Symbolic_Regression_OverLeaf_v2 && ~/.local/opt/tectonic/tectonic -X compile terceira_fase.tex
   ```
   No Overleaf, envie a pasta `Symbolic_Regression_OverLeaf_v2/` como um projeto novo.
4. Faça o versionamento nos repositórios privados:
   ```bash
   cd ../../OTFT-SR && git add logs/budget1k && git commit -m "Add 1K-sample p-OTFT runs" && git push personal main
   cd ../LLM-SR && git add Symbolic_Regression_OverLeaf_v2 report && git commit -m "Report 1K-sample p-OTFT runs" && git push personal main
   ```

## 8. Validação dos scores (programas complexos) — 11/12/2026

Na primeira rodada de 1K, o Mistral com RAG escreveu programas que retornam números complexos (seguindo uma passagem recuperada sobre "condutividade complexa" de OTFT). O `evaluate` dos specs calculava `float(np.mean((pred - y)**2))`, que descarta a parte imaginária; assim `Re[(a+ib)^2] = a^2 - b^2` podia ser negativo e o score (−MSE) positivo, chegando a 3e73. Esses programas lideraram o buffer e guiaram a busca.

Correções:
- `OTFT-SR/specifications/*.txt`: `evaluate` agora rejeita predições complexas (`np.iscomplexobj`).
- `report/eval_utils.py`: amostras com score > 0 contam como inválidas; `predict` passa cópias das colunas de entrada, porque um programa alterava o array in-place e corrompia a avaliação dos seguintes.

As 4 execuções contaminadas estão preservadas em `OTFT-SR/logs/budget1k_complex_exploit/` e foram refeitas com:

```bash
VARIANTS=rag LOG_ROOT="$PWD/OTFT-SR/logs/budget1k" MAX_SAMPLES=1000 NGL=99 \
  nohup setsid LLM-SR/report/run_llm_comparison.sh mistral7b > OTFT-SR/logs/budget1k_rerun_mistral_rag.log 2>&1 &
```
