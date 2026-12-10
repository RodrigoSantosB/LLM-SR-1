#!/usr/bin/env bash
# Rodada de 1K amostras do LLM-SR nos p-OTFTs: Org1-Org4 x {Qwen4, Mistral-7B} x {sem RAG, RAG}.
#
# Uso:
#   LLM-SR/report/run_otft_1k.sh check    confere GPU/porta e lista as 16 execuções (não roda nada)
#   LLM-SR/report/run_otft_1k.sh start    inicia em segundo plano (pode fechar o terminal)
#   LLM-SR/report/run_otft_1k.sh status   progresso de cada execução (use: watch -n 60 ... status)
#   LLM-SR/report/run_otft_1k.sh log      acompanha o log ao vivo (Ctrl-C só sai da visualização)
#   LLM-SR/report/run_otft_1k.sh stop     interrompe tudo (a execução em andamento é refeita depois)
#
# Saídas em OTFT-SR/logs/budget1k/ (as execuções de 100 amostras não são tocadas).
# Rodar 'start' de novo retoma: execuções completas são puladas. Detalhes: report/PIPELINE_OTFT_BUDGETS.md
set -uo pipefail

SAMPLES=1000
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOG_ROOT="$WORKSPACE/OTFT-SR/logs/budget1k"
BATCH_LOG="$WORKSPACE/OTFT-SR/logs/budget1k_batch.log"
PID_FILE="$WORKSPACE/OTFT-SR/logs/budget1k_batch.pid"
RUNNER="$SCRIPT_DIR/run_llm_comparison.sh"
NGL="${NGL:-99}"   # 99 = Mistral inteiro na GPU (LM Studio fechado); use NGL=fit se a GPU estiver ocupada

# Detecta a rodada pelo processo, mesmo se iniciada fora deste script (nohup manual).
is_running() { pgrep -f "run_llm_comparison.sh" >/dev/null 2>&1; }

check() {
  if is_running; then
    echo "Há uma rodada em andamento (GPU e porta 8080 em uso por ela). Use: $0 status"
    return 1
  fi
  echo "== GPU"
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  echo "   memória em uso: ${used:-?} / ${total:-?} MiB"
  if [ -n "${used:-}" ] && [ "$used" -gt 1500 ]; then
    echo "   AVISO: GPU ocupada (LM Studio aberto?). Feche-o, ou rode com NGL=fit (Mistral mais lento)."
  fi
  echo "== Porta 8080"
  if curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "   OCUPADA: já há um servidor respondendo. Feche-o antes de iniciar."; return 1
  else
    echo "   livre"
  fi
  echo "== Plano"
  for m in qwen4 mistral7b; do
    DRY_RUN=1 LOG_ROOT="$LOG_ROOT" MAX_SAMPLES=$SAMPLES "$RUNNER" "$m" | sed 's/^/   /'
  done
}

start() {
  if is_running; then echo "Já está rodando. Use: $0 status"; exit 0; fi
  check || exit 1
  echo
  read -r -p "Iniciar a rodada de 1K agora? [s/N] " ans
  [[ "$ans" =~ ^[sSyY]$ ]] || { echo "Cancelado."; exit 0; }
  cd "$WORKSPACE" || exit 1
  nohup setsid bash -c "
    echo \"=== início: \$(date '+%F %T')\"
    LOG_ROOT='$LOG_ROOT' MAX_SAMPLES=$SAMPLES '$RUNNER' qwen4
    NGL='$NGL' LOG_ROOT='$LOG_ROOT' MAX_SAMPLES=$SAMPLES '$RUNNER' mistral7b
    echo \"=== fim: \$(date '+%F %T')\"
  " >>"$BATCH_LOG" 2>&1 < /dev/null &
  echo $! > "$PID_FILE"
  echo "Iniciado (pid $!). Pode fechar o terminal."
  echo "Acompanhe com:  $0 status   ou   $0 log"
}

status() {
  if is_running; then echo "Estado: RODANDO"; else echo "Estado: parado"; fi
  echo
  printf "%-26s %9s  %s\n" "execução" "amostras" "situação"
  done_n=0; total_s=0
  for m in qwen4 mistral7b; do
    for org in 1 2 3 4; do
      for v in norag rag; do
        name="org${org}_${m}_${v}_s7"; d="$LOG_ROOT/$name"
        n=$(find "$d/samples" -maxdepth 1 -name 'samples_*.json' 2>/dev/null | wc -l)
        total_s=$((total_s + n))
        if [ "$n" -ge $((SAMPLES + 1)) ]; then st="completa"; done_n=$((done_n + 1))
        elif [ "$n" -gt 0 ]; then st="em andamento ($((100 * n / (SAMPLES + 1)))%)"
        else st="na fila"; fi
        printf "%-26s %9s  %s\n" "$name" "$n" "$st"
      done
    done
  done
  echo
  echo "Completas: $done_n/16   (total geral: $((100 * total_s / (16 * (SAMPLES + 1))))% das amostras)"
  if [ -f "$BATCH_LOG" ]; then
    echo; echo "Últimas linhas do log:"; tail -n 4 "$BATCH_LOG" | sed 's/^/   /'
    grep -q "FAILED" "$BATCH_LOG" && echo "   ATENÇÃO: há execuções com FAILED; veja o stdout.log da pasta indicada."
  fi
}

stop() {
  if is_running; then
    # ordem: o lote (para não iniciar a próxima execução), o runner Python, o servidor
    pkill -TERM -f "run_llm_comparison.sh" 2>/dev/null
    pkill -TERM -f "log-directory $LOG_ROOT" 2>/dev/null
    sleep 3
    pkill -TERM -f "llama-server.*--port 8080" 2>/dev/null
    rm -f "$PID_FILE"
    echo "Parado. Para continuar depois: $0 start (a execução interrompida é refeita do zero)."
  else
    echo "Nada rodando."
  fi
}

case "${1:-}" in
  check) check ;;
  start) start ;;
  status) status ;;
  log) touch "$BATCH_LOG"; tail -f "$BATCH_LOG" ;;
  stop) stop ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
