#!/bin/bash
# Prepare $WORK/<task>/home for the sandboxed agent: the engine's configuration and model access, plus the skill
# cards named on the command line (default: top-level cards in ../skills). Pass ascend-opt to install the
# Ascend collection. Records the engine in $WORK/<task>/engine, where
# clawo/run.sh reads it.
#   usage: [ENGINE=auto|codex|claude|agy] setup_home.sh <task> [skill ...]
#
# ENGINE=auto (default) takes Codex when Codex model access is found, else Claude Code, else Antigravity.
#
# Codex model access, the first one found:
#   - goal/codex.env (OPENAI_API_KEY, OPENAI_BASE_URL, optionally CODEX_MODEL): an OpenAI-compatible endpoint;
#   - CODEX_AUTH_JSON=<path to a Codex login's auth.json>: the ChatGPT login is copied into the task's home
#     (mode 600) and Codex uses its built-in provider. CODEX_MODEL is still honoured;
#   - OPENAI_API_KEY in this shell (OPENAI_BASE_URL defaults to https://api.openai.com/v1): written to
#     goal/codex.env (mode 600, git-ignored), because `clawo serve` does not see this shell's environment;
#   - this host's Codex login, $CODEX_HOME/auth.json (default ~/.codex), as with CODEX_AUTH_JSON.
# Claude Code model access, the first one found:
#   - goal/claude.env (ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN or CLAUDE_CODE_OAUTH_TOKEN; optionally
#     ANTHROPIC_BASE_URL, ANTHROPIC_MODEL);
#   - any of those variables in this shell: written to goal/claude.env (mode 600, git-ignored);
#   - this host's Claude Code login, $CLAUDE_CONFIG_DIR/.credentials.json (default ~/.claude; Linux keeps the login
#     in that file): copied into the task's home (mode 600).
#     A long-lived token for a headless host: `claude setup-token`, then export CLAUDE_CODE_OAUTH_TOKEN.
# Antigravity (agy) model access, the first one found:
#   - goal/agy.env with GEMINI_API_KEY, or AGY_ADC_AUTH with GOOGLE_CLOUD_PROJECT;
#   - GEMINI_API_KEY or AGY_ADC_AUTH in this shell, when there is no goal/agy.env: written to goal/agy.env (mode
#     600, git-ignored);
#   - this host's agy login, $AGY_LOGIN (default ~/.gemini/antigravity-cli/antigravity-oauth-token, where agy keeps
#     it on Linux; run `agy` once and sign in): copied into the task's home (mode 600). The models are those of the
#     account's plan (`agy models`).
#   With AGY_ADC_AUTH, the Application Default Credentials file ($GOOGLE_APPLICATION_CREDENTIALS, default
#   ~/.config/gcloud/application_default_credentials.json) is copied into the task's home (mode 600), where agy
#   finds it inside the sandbox. goal/agy.env may also hold only AGY_MODEL / AGY_EFFORT, with the login for access.
# A login copied into the task's home should be deleted with the home when the run is over.
# A ChatGPT login rotates its refresh token: once the host's own Codex refreshes, a copy made earlier can no longer
# refresh ("refresh token was already used") and the goal fails within seconds; if the copy refreshes first, the
# host is logged out. Run this right before launching (and again before a relaunch), or use an API key.
set -euo pipefail
TASK=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
T=${WORK:?set WORK}/$TASK
CODEX_ENVF=${CODEX_ENV:-$HERE/codex.env}
CLAUDE_ENVF=${CLAUDE_ENV:-$HERE/claude.env}
CLAUDE_VARS="ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN"
AGY_ENVF=${AGY_ENV:-$HERE/agy.env}
AGY_VARS="GEMINI_API_KEY AGY_ADC_AUTH"
AGY_LOGIN=${AGY_LOGIN:-$HOME/.gemini/antigravity-cli/antigravity-oauth-token}

# Which model access exists for an engine: prints the source, or nothing.
codex_access() {
  if [ -f "$CODEX_ENVF" ]; then echo env
  elif [ -n "${CODEX_AUTH_JSON:-}" ]; then echo login
  elif [ -n "${OPENAI_API_KEY:-}" ]; then echo shell
  elif [ -f "${CODEX_HOME:-$HOME/.codex}/auth.json" ]; then echo host-login
  fi
}
claude_access() {
  if [ -f "$CLAUDE_ENVF" ]; then echo env; return; fi
  for v in $CLAUDE_VARS; do [ -n "${!v:-}" ] && { echo shell; return; }; done
  if [ -f "${CLAUDE_CONFIG_DIR:-$HOME/.claude}/.credentials.json" ]; then echo host-login; fi
}
# Prints env-api-key, env-adc, shell-api-key, shell-adc or login, or nothing. The env file is read in a clean
# subshell, so a key in this shell does not count as the file's and quotes/exports/comments behave like sandbox.sh.
agy_access() {
  if [ -f "$AGY_ENVF" ]; then
    local mode
    mode=$(env -i PATH="$PATH" bash -c '
      set +u
      . "$1" 2>/dev/null || exit 0
      if [ -n "${GEMINI_API_KEY:-}" ]; then echo env-api-key
      elif [ -n "${AGY_ADC_AUTH:-}" ] && [ "${AGY_ADC_AUTH}" != "0" ] && [ "${AGY_ADC_AUTH}" != "false" ]; then echo env-adc
      fi
    ' _ "$AGY_ENVF")
    if [ -n "$mode" ]; then echo "$mode"; return; fi
  else
    if [ -n "${GEMINI_API_KEY:-}" ]; then echo shell-api-key; return; fi
    if [ -n "${AGY_ADC_AUTH:-}" ] && [ "${AGY_ADC_AUTH}" != "0" ] && [ "${AGY_ADC_AUTH}" != "false" ]; then echo shell-adc; return; fi
  fi
  if [ -f "$AGY_LOGIN" ]; then echo login; fi
}
# Persist variables from this shell into a git-ignored env file the sandbox sources.
write_env() {
  local f=$1; shift
  (umask 077; for v in "$@"; do if [ -n "${!v:-}" ]; then printf '%s=%q\n' "$v" "${!v}"; fi; done > "$f")
  echo "wrote $f from this shell's environment"
}

ENGINE=${ENGINE:-auto}
if [ "$ENGINE" = auto ]; then
  if [ -n "$(codex_access)" ]; then ENGINE=codex
  elif [ -n "$(claude_access)" ]; then ENGINE=claude
  elif [ -n "$(agy_access)" ]; then ENGINE=agy
  else
    echo "no model access found for Codex, Claude Code or Antigravity; see the header of $0"; exit 1
  fi
fi

SKILLS_SRC=$HERE/../skills
case $ENGINE in
codex)
  C=$T/home/.codex
  [ -L "$C/skills" ] && rm "$C/skills"   # the link a Claude Code setup of this task left
  mkdir -p "$C/skills"
  case $(codex_access) in
    shell) OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://api.openai.com/v1}
           write_env "$CODEX_ENVF" OPENAI_API_KEY OPENAI_BASE_URL CODEX_MODEL; MODE=endpoint ;;
    env) MODE=endpoint ;;
    login) MODE=login ;;
    host-login) CODEX_AUTH_JSON=${CODEX_HOME:-$HOME/.codex}/auth.json; MODE=login ;;
    *) echo "no Codex model access: cp $HERE/codex.env.example $CODEX_ENVF and fill it in, or log in with codex"
       exit 1 ;;
  esac
  if [ $MODE = endpoint ]; then
    set -a; . "$CODEX_ENVF"; set +a
    : "${OPENAI_API_KEY:?set OPENAI_API_KEY in $CODEX_ENVF}" "${OPENAI_BASE_URL:?set OPENAI_BASE_URL in $CODEX_ENVF}"
  else
    [ -f "$CODEX_AUTH_JSON" ] || { echo "CODEX_AUTH_JSON=$CODEX_AUTH_JSON does not exist"; exit 1; }
    install -m 600 "$CODEX_AUTH_JSON" "$C/auth.json"
  fi
  python3 - "$HERE/codex/config.toml.example" "$C/config.toml" "$T/ws" "$MODE" <<'PY'
import os, sys
src, dst, ws, mode = sys.argv[1:]
text = open(src).read()
model = os.environ.get('CODEX_MODEL', '').strip()
if model:
    text = text.replace('{CODEX_MODEL}', model)
else:
    text = '\n'.join(l for l in text.split('\n') if '{CODEX_MODEL}' not in l)
if mode == 'login':
    # Codex's built-in provider with the copied login: drop the custom endpoint.
    out, skip = [], False
    for l in text.split('\n'):
        if l.startswith('[model_providers.'):
            skip = True
            continue
        if skip and l.startswith('['):
            skip = False
        if skip or l.startswith('model_provider '):
            continue
        out.append(l)
    text = '\n'.join(out)
else:
    text = text.replace('{OPENAI_BASE_URL}', os.environ['OPENAI_BASE_URL'])
text = text.replace('{WORKSPACE}', ws)
open(dst, 'w').write(text)
PY
  DONE="wrote $C/config.toml ($MODE)"
  ;;
claude)
  C=$T/home/.claude; mkdir -p "$C/skills"
  case $(claude_access) in
    shell) write_env "$CLAUDE_ENVF" $CLAUDE_VARS ANTHROPIC_BASE_URL ANTHROPIC_MODEL; MODE="env" ;;
    env) MODE="env" ;;
    host-login) install -m 600 "${CLAUDE_CONFIG_DIR:-$HOME/.claude}/.credentials.json" "$C/.credentials.json"; MODE=login ;;
    *) echo "no Claude Code model access: cp $HERE/claude.env.example $CLAUDE_ENVF and fill it in, or log in with claude"
       exit 1 ;;
  esac
  # A fresh home would otherwise start with onboarding and ask to trust the workspace.
  [ -f "$T/home/.claude.json" ] || python3 - "$T/home/.claude.json" "$T/ws" <<'PY'
import json, sys
dst, ws = sys.argv[1:]
json.dump({'hasCompletedOnboarding': True, 'projects': {ws: {'hasTrustDialogAccepted': True}}}, open(dst, 'w'))
PY
  # Task material names ~/.codex/skills; on Claude Code the same cards are its own skills.
  mkdir -p "$T/home/.codex"
  [ -d "$T/home/.codex/skills" ] && [ ! -L "$T/home/.codex/skills" ] || ln -sfn ../.claude/skills "$T/home/.codex/skills"
  DONE="wrote $C ($MODE)"
  ;;
agy)
  C=$T/home/.gemini/config; mkdir -p "$C/skills"
  ACCESS=$(agy_access)
  case $ACCESS in shell-*) write_env "$AGY_ENVF" $AGY_VARS GOOGLE_CLOUD_PROJECT GOOGLE_CLOUD_LOCATION AGY_MODEL AGY_EFFORT ;; esac
  case $ACCESS in
    *-api-key) MODE=api-key ;;
    *-adc)
      MODE=adc
      ADC=${GOOGLE_APPLICATION_CREDENTIALS:-$HOME/.config/gcloud/application_default_credentials.json}
      [ -f "$ADC" ] || { echo "no Application Default Credentials at $ADC: gcloud auth application-default login"; exit 1; }
      mkdir -p "$T/home/.config/gcloud"
      install -m 600 "$ADC" "$T/home/.config/gcloud/application_default_credentials.json" ;;
    login)
      MODE=login
      mkdir -p "$T/home/.gemini/antigravity-cli"
      install -m 600 "$AGY_LOGIN" "$T/home/.gemini/antigravity-cli/antigravity-oauth-token" ;;
    *) echo "no Antigravity model access: sign in with agy on this host, or cp $HERE/agy.env.example $AGY_ENVF and set GEMINI_API_KEY (or AGY_ADC_AUTH)"
       exit 1 ;;
  esac
  # Task material names ~/.codex/skills; on Antigravity the same cards are its own skills.
  mkdir -p "$T/home/.codex"
  [ -d "$T/home/.codex/skills" ] && [ ! -L "$T/home/.codex/skills" ] || ln -sfn ../.gemini/config/skills "$T/home/.codex/skills"
  DONE="wrote $C ($MODE)"
  ;;
*) echo "ENGINE must be auto, codex, claude or agy"; exit 1 ;;
esac

ASCEND_SKILLS_SRC=$SKILLS_SRC/ascend-opt
if [ "$#" -eq 0 ]; then
  cards=("$SKILLS_SRC"/*/SKILL.md)
else
  cards=()
  for name in "$@"; do
    if [ "$name" = ascend-opt ]; then
      cards+=("$ASCEND_SKILLS_SRC"/*/SKILL.md)
    elif [ -f "$SKILLS_SRC/$name/SKILL.md" ]; then
      cards+=("$SKILLS_SRC/$name/SKILL.md")
    else
      cards+=("$ASCEND_SKILLS_SRC/$name/SKILL.md")
    fi
  done
fi

install_ascend_index=false
for card in "${cards[@]}"; do
  [ -f "$card" ] || continue
  cp -r -- "${card%/SKILL.md}" "$C/skills/"
  if [[ "$card" == "$ASCEND_SKILLS_SRC/"* ]]; then
    install_ascend_index=true
  fi
done
if "$install_ascend_index"; then
  cp -- "$ASCEND_SKILLS_SRC/upstream.md" "$C/skills/upstream.md"
fi
echo "$ENGINE" > "$T/engine"
echo "$DONE; engine $ENGINE; skills: $(ls "$C/skills" | tr '\n' ' ')"
