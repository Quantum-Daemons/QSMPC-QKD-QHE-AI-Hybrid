#!/usr/bin/env bash
# Confidentiality guards for what the repository publishes: file NAMES and file CONTENTS.
#
# WHY THE CONTENT CHECKS (2026-10-29). The name checks passed for months while three things leaked
# through file contents: the demo's host name in a compose comment and in the verification log, a
# local home path (whose user name is the deploy login) inside two tracked LaTeX build files, and
# local-only notes named in three prose documents. All three were removed from the whole git
# history that day; these checks keep them from coming back.
#
# The deploy values and the local-only names are read from .env.demo when it exists (it is git-ignored
# and per machine), so the values themselves never appear here. CI has no .env.demo and runs the other checks. A finding
# names the file, never the value. Run: make check-secrets   (or: bash scripts/check_secrets.sh)
set -u
fail=0
ok() { printf 'OK: %s\n' "$1"; }
bad() { printf 'FAIL: %s\n' "$1"; fail=1; }

# --- names --------------------------------------------------------------------------------------
# Only these Markdown files belong at the root (.gitignore says the same): a note kept locally there is
# refused by default, whatever it is called, so nothing here needs to name it.
extra=$(git ls-files -- '*.md' | grep -v / | grep -vxE 'README\.md|DATA_LICENSES\.md|SECURITY\.md|CONTRIBUTING\.md|CHANGELOG\.md')
if [ -n "$extra" ]; then bad "an unexpected Markdown file is tracked at the root: $(echo $extra)"; else ok "no unexpected Markdown file at the root"; fi
if git ls-files | grep -q '\.docx$'; then bad "a .docx is tracked"; else ok "report .docx untracked"; fi
if git ls-files -z | tr '\0' '\n' | grep -qP '[\x{3040}-\x{309F}\x{30A0}-\x{30FF}\x{4E00}-\x{9FFF}]'; then
  bad "a file with a Japanese name is tracked - this repository's tracked files are English-named"
else ok "no CJK-named file tracked"; fi
# Files that support the checks on one machine live under private/, which .gitignore names and nothing may track.
if git ls-files | grep -q '^private/'; then
  bad "a file under private/ is tracked - that folder is never published"
else ok "nothing under private/ tracked"; fi
# Round 86: the technical report and the verification summary are kept in a separate private
# repository, by the owner's choice, and return here under no path.
if git ls-files | grep -qE '^report/|(^|/)(technical-report|verification-summary)\.(pdf|tex)$'; then
  bad "the technical report or the verification summary is tracked - both left this repository in Round 86"
else ok "technical report and summary untracked"; fi

# A PDF that ever entered the history and is no longer tracked was removed for a reason - on 2026-10-31
# four reference PDFs with no redistribution grant were rewritten out of the whole history. Reachable
# history must hold no PDF that the tree has dropped, so pushing an old branch back fails here. This
# needs the full history: a shallow clone (CI's checkout) sees only its own commits.
if [ "$(git rev-parse --is-shallow-repository 2>/dev/null)" = "true" ]; then
  ok "shallow clone; the history check runs where the full history is (scripts/ci_local.sh)"
else
  gone=$(comm -23 <(git log --all --format= --name-only --diff-filter=A -- '*.pdf' | sort -u) \
                  <(git ls-files '*.pdf' | sort -u))
  if [ -n "$gone" ]; then bad "a PDF removed from the tree is still in the history: $(echo "$gone" | head -3 | tr '\n' ' ')"
  else ok "no PDF in the history that the tree has dropped"; fi
fi

# --- contents -----------------------------------------------------------------------------------
# An absolute home directory names a local account. /home/user/ is the placeholder and passes.
# `git grep -E` everywhere, then GNU grep's PCRE for the placeholder: a git built without PCRE would
# make `git grep -P` fail, and an empty result would read as a pass.
homes=$(git grep -nIE '/(home|Users)/[A-Za-z0-9._-]+/' -- . | grep -P '/(home|Users)/(?!user/)[A-Za-z0-9._-]+/' | cut -d: -f1 | sort -u)
if [ -n "$homes" ]; then bad "an absolute home path is tracked in: $(echo $homes)"; else ok "no absolute home paths"; fi

# The deploy target and any local-only names, from the per-machine env file. QSH_DEMO_PROVIDER and
# QSH_PRIVATE_NAMES (one per line) are optional. Also the host's REGISTERED DOMAIN (2026-10-30): a sibling
# site under the same domain was linked from a page, and it resolved to the demo's own address, so naming
# the domain anywhere names the box. Two labels, or three under a generic second level (co.jp, ac.uk,
# com.au ...), so the check never widens to a TLD. QSH_PUBLIC_HOSTS (space-separated, exact host names)
# lists hosts under that domain that do NOT name the box and may be linked (owner's choice, 2026-11-05):
# an occurrence of one is removed before the domain is looked for, and nothing else is excused.
if [ -f .env.demo ]; then
  vals=$( (set -a; . ./.env.demo >/dev/null 2>&1; set +a
           url=${QSH_DEMO_URL:-}; h=${url#*://}; h=${h%%/*}; h=${h%%:*}; ssh_user=${QSH_DEMO_SSH:-}; ssh_user=${ssh_user%%@*}
           lab=(); [ -n "$h" ] && IFS=. read -r -a lab <<< "$h"; n=${#lab[@]}; d=""
           if [ "$n" -ge 3 ] && [[ ${lab[n-2]} =~ ^(co|ac|go|or|ne|com|net|org|gov|edu)$ ]]; then
             d="${lab[n-3]}.${lab[n-2]}.${lab[n-1]}"
           elif [ "$n" -ge 2 ]; then d="${lab[n-2]}.${lab[n-1]}"; fi
           printf '%s\n%s\n%s\n%s\n%s\n%s\n' "$h" "$ssh_user" "${QSH_DEMO_PROVIDER:-}" "${PROXY_NETWORK:-}" "${QSH_DEMO_DIR:-}" "${QSH_PRIVATE_NAMES:-}"
           printf 'DOMAIN=%s\n' "$d") )
  public=$( (set -a; . ./.env.demo >/dev/null 2>&1; set +a; printf '%s' "${QSH_PUBLIC_HOSTS:-}") )
  leaked=""
  while IFS= read -r v; do
    case "$v" in
      DOMAIN=*)
        v=${v#DOMAIN=}
        [ ${#v} -ge 4 ] || continue
        for f in $(git grep -IlF -- "$v" 2>/dev/null); do
          left=$(git show ":$f" 2>/dev/null)
          for p in $public; do left=${left//"$p"/}; done
          case "$left" in *"$v"*) leaked="$leaked $f";; esac
        done
        ;;
      *)
        [ ${#v} -ge 4 ] || continue
        f=$(git grep -IlF -- "$v" 2>/dev/null)
        [ -n "$f" ] && leaked="$leaked $(echo $f)"
        ;;
    esac
  done <<< "$vals"
  if [ -n "$leaked" ]; then bad "a value from .env.demo appears in tracked files:$leaked"; else ok "no deploy values from .env.demo tracked"; fi
else
  ok "no .env.demo on this machine; deploy values not checked here"
fi

exit $fail
