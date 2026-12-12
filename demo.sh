#!/usr/bin/env bash
# Demo: trajectories -> EventSign password + behavior models -> self-service enroll / verify.
# Free users user1, user2 (data/<user>/<PW>/s1-s5.csv) choose whether to register. The background
# cohort (user3, user4) is pre-enrolled in weights/cohort.npz as negatives only. Every step goes
# through eventsign.sh.
#
# Scenarios, each with its own profile directory demo_profiles/<scenario>:
#   A  only user1 registers               accounts user1-pw1, -pw2, -pw3
#   B  only user2 registers               accounts user2-pw1, -pw2, -pw3
#   C  both register, user1 first, then user2 (user2's accounts also hold user1's
#      enrollment as negatives)
# Per account (enrollment: sessions 1-3 of its password):
#   genuine          the owner's sessions 4-5                             expected ACCEPT
#   other user       the other free user writing the same password:
#                    A/B not registered, sessions 1-5; C registered,
#                    sessions 4-5                                          expected REJECT
#   wrong password   the owner's sessions 4-5 of the other two passwords  expected REJECT
#
# Passwords: those in data/user1 (tools/build_data.py; default F8J2W7 M2H9 R4T5).
# Note: thresholds were calibrated on all six passwords of user1 / user2, these three included.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"   # all paths below are relative to this folder
DATA=data
read -ra PASSWORDS <<< "$(ls "$DATA/user1" | tr '\n' ' ')"
(( ${#PASSWORDS[@]} == 3 )) || { echo "data/user1 must hold exactly three passwords" >&2; exit 2; }
ROOT_PROFILES=demo_profiles
rm -rf "$ROOT_PROFILES"
declare -a SUMMARY        # "<scenario> <account> <category> <expected> <got>"

traj() { echo "$DATA/$1/$2/s$3.csv"; }                     # user pw session
other() { [[ $1 == user1 ]] && echo user2 || echo user1; }

enroll() {   # enroll <scenario> <user> <n>
  local pw=${PASSWORDS[$(($3 - 1))]}
  ./eventsign.sh --profiles "$ROOT_PROFILES/$1" enroll --user "$2-pw$3" --password "$pw" \
    "$(traj "$2" "$pw" 1)" "$(traj "$2" "$pw" 2)" "$(traj "$2" "$pw" 3)" | sed 's/^/    /'
}

verify() {   # verify <scenario> <account> <category> <expected> <full|brief> <labels "|"-separated> <input>...
  local scenario=$1 account=$2 category=$3 expected=$4 style=$5 labels=$6; shift 6
  local flag=--brief; [[ $style == full ]] && flag=""
  local out; out="$(./eventsign.sh --profiles "$ROOT_PROFILES/$scenario" verify $flag --user "$account" "$@" 2>&1)"
  IFS='|' read -ra L <<< "$labels"
  local i=0 line got
  while IFS= read -r line; do
    if [[ $line != RESULT:* ]]; then echo "    $line"; continue; fi
    got=$(awk '{print $2}' <<< "$line")
    if [[ $style == full ]]; then echo "    $line"
    else printf '    %-28s -> %-10s expected %-6s %s\n' "${L[$i]}" "$account" "$expected" "${line#RESULT: }"; fi
    SUMMARY+=("$scenario $account $category $expected $got"); i=$((i + 1))
  done <<< "$out"
}

check_account() {   # check_account <scenario> <user> <n> <other registered: yes|no> <full|brief>
  local scenario=$1 u=$2 n=$3 registered=$4 style=$5 pw=${PASSWORDS[$(($3 - 1))]} acct="$2-pw$3"
  local o; o=$(other "$u")
  verify "$scenario" "$acct" genuine ACCEPT "$style" "$u $pw s4 (genuine)|$u $pw s5 (genuine)" \
    "$(traj "$u" "$pw" 4)" "$(traj "$u" "$pw" 5)"
  local files=() labels=() sessions=(1 2 3 4 5) tag="not registered"
  [[ $registered == yes ]] && { sessions=(4 5); tag="registered"; }
  for k in "${sessions[@]}"; do files+=("$(traj "$o" "$pw" "$k")"); labels+=("$o $pw s$k ($tag)"); done
  verify "$scenario" "$acct" other-user REJECT brief "$(IFS='|'; echo "${labels[*]}")" "${files[@]}"
  files=(); labels=()
  for w in "${PASSWORDS[@]}"; do [[ $w == "$pw" ]] && continue
    for k in 4 5; do files+=("$(traj "$u" "$w" "$k")"); labels+=("$u $w s$k (wrong pw)"); done; done
  verify "$scenario" "$acct" wrong-password REJECT brief "$(IFS='|'; echo "${labels[*]}")" "${files[@]}"
}

echo "=== 0. data: free users user1, user2; background cohort user3, user4 (weights/cohort.npz) ==="
for n in 1 2 3; do echo "  pw$n = ${PASSWORDS[$((n - 1))]}"; done

for scenario in A B C; do
  case $scenario in
    A) registrants=(user1);       title="only user1 registers" ;;
    B) registrants=(user2);       title="only user2 registers" ;;
    C) registrants=(user1 user2); title="both register (user1 first, then user2)" ;;
  esac
  echo; echo "=== scenario $scenario: $title ==="
  echo "--- enrollment (sessions 1-3)"
  for n in 1 2 3; do for u in "${registrants[@]}"; do enroll "$scenario" "$u" "$n"; done; done
  echo "--- verification"
  for n in 1 2 3; do for u in "${registrants[@]}"; do
    style=brief; [[ $scenario == A ]] && style=full
    registered=no; (( ${#registrants[@]} == 2 )) && registered=yes
    check_account "$scenario" "$u" "$n" "$registered" "$style"
  done; done
done

echo; echo "=== summary: accepted / attempts ==="
printf '%s\n' "${SUMMARY[@]}" | awk '
  { k = $1 SUBSEP $2 SUBSEP $3; n[k]++; if ($5 == "ACCEPT") a[k]++
    if (!(($1 SUBSEP $2) in seen)) { seen[$1 SUBSEP $2] = 1; order[++m] = $1 SUBSEP $2 }
    S = $1 SUBSEP $3; NS[S]++; if ($5 == "ACCEPT") AS[S]++
    N[$3]++; if ($5 == "ACCEPT") A[$3]++; if ($4 == $5) ok++; tot++ }
  END {
    split("genuine other-user wrong-password", cat, " ")
    printf "  %-9s %-10s %9s %12s %16s\n", "scenario", "account", "genuine", "other-user", "wrong-password"
    last = ""
    for (i = 1; i <= m; i++) { split(order[i], p, SUBSEP)
      if (last != "" && p[1] != last) {
        for (c = 1; c <= 3; c++) cell[c] = (AS[last SUBSEP cat[c]] + 0) "/" (NS[last SUBSEP cat[c]] + 0)
        printf "  %-9s %-10s %9s %12s %16s\n", "", "(all)", cell[1], cell[2], cell[3] }
      for (c = 1; c <= 3; c++) { k = order[i] SUBSEP cat[c]; cell[c] = (a[k] + 0) "/" (n[k] + 0) }
      printf "  %-9s %-10s %9s %12s %16s\n", p[1], p[2], cell[1], cell[2], cell[3]; last = p[1] }
    for (c = 1; c <= 3; c++) cell[c] = (AS[last SUBSEP cat[c]] + 0) "/" (NS[last SUBSEP cat[c]] + 0)
    printf "  %-9s %-10s %9s %12s %16s\n\n", "", "(all)", cell[1], cell[2], cell[3]
    printf "  genuine accepted (TAR):          %d / %d\n", A["genuine"], N["genuine"]
    printf "  impostor attempts accepted:      %d / %d\n", A["other-user"] + A["wrong-password"], N["other-user"] + N["wrong-password"]
    printf "  decisions as expected:           %d / %d\n", ok, tot }'
