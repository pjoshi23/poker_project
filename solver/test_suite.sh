#!/bin/bash

# Comprehensive Test Suite for NLH MCCFR Solver
# Tests all streets, positions, and common scenarios

echo "=========================================="
echo "NLH MCCFR Solver - Comprehensive Test Suite"
echo "=========================================="
echo ""

ITERATIONS=5000  # Adjust for speed vs accuracy

# Color codes for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

run_test() {
    local test_name=$1
    local cards=$2
    local pos=$3
    local board=$4
    local history=$5
    
    echo -e "${YELLOW}TEST: ${test_name}${NC}"
    echo "Command: ./nlh_solver $cards $pos $board \"$history\" $ITERATIONS"
    ./nlh_solver $cards $pos $board "$history" $ITERATIONS | grep -A 20 "Recommended Strategy"
    echo ""
    echo "----------------------------------------"
    echo ""
}

# ====================
# PREFLOP TESTS
# ====================
echo "=========================================="
echo "PREFLOP TESTS"
echo "=========================================="
echo ""

run_test "1. Premium hand (AA) in SB - Opening action" \
    "AhAs" 0 "-" "-" 

run_test "2. Premium hand (KK) in BB - Facing SB limp" \
    "KhKs" 1 "-" "C"

run_test "3. Medium hand (JJ) in SB - Facing BB 3bet" \
    "JhJs" 0 "-" "CP"

run_test "4. Weak hand (72o) in SB - Opening action" \
    "7h2c" 0 "-" "-"

run_test "5. Weak hand (72o) in BB - Facing SB limp" \
    "7h2c" 1 "-" "C"

run_test "6. AK in SB - Facing 3bet and deciding to 4bet or call" \
    "AhKs" 0 "-" "CPC"

run_test "7. Small pair (33) in BB - Facing SB raise" \
    "3h3d" 1 "-" "P"

# ====================
# FLOP TESTS
# ====================
echo "=========================================="
echo "FLOP TESTS"
echo "=========================================="
echo ""

run_test "8. Top pair (AK on AQ7) OOP - Opening action after limp" \
    "AhKs" 0 "Ad7h2c" "CC|"

run_test "9. Top pair (AK on AQ7) IP - Facing check" \
    "AhKs" 1 "AdQh7c" "CC|k"

run_test "10. Overpair (QQ on J83) OOP - Facing bet after check" \
    "QhQd" 0 "Jh8d3c" "CC|kP"

run_test "11. Gutshot (JT on K92) OOP - Opening action" \
    "JhTs" 0 "Kd9h2c" "CPC|"

run_test "12. Air (72o on AKQ) OOP - Facing bet" \
    "7h2c" 0 "AdKdQh" "CC|kP"

run_test "13. Flush draw (AhKh on Qh9h3c) IP - Facing check" \
    "AhKh" 1 "Qh9h3c" "CC|k"

run_test "14. Two pair (AK on AK7) OOP - After 3bet pot" \
    "AhKs" 0 "AdKc7h" "CPC|"

run_test "15. Bottom pair (76 on AK7) IP - Facing bet" \
    "7h6s" 1 "AdKc7h" "CC|kP"

# ====================
# TURN TESTS
# ====================
echo "=========================================="
echo "TURN TESTS"
echo "=========================================="
echo ""

run_test "16. Top two pair (AK on AK74) OOP - After betting flop" \
    "AhKs" 0 "AdKc7h4d" "CC|PC|"

run_test "17. Flush draw completes (AhKh on Qh9h3c2h) IP - Facing check" \
    "AhKh" 1 "Qh9h3c2h" "CC|kPC|k"

run_test "18. Missed draw (JT on K923) OOP - Facing bet after check" \
    "JhTs" 0 "Kd9h2c3s" "CC|kPC|kP"

run_test "19. Set (77 on 7K2Q) IP - After check-calling flop" \
    "7h7d" 1 "7cKh2dQs" "CC|kCk|k"

run_test "20. Overpair (QQ on J835) OOP - After double barrel" \
    "QhQd" 0 "Jh8d3c5s" "CC|PP|"

run_test "21. Weak pair (89 on 987K) IP - Facing turn bet" \
    "8h9s" 1 "9d8c7hKd" "CC|kCk|P"

# ====================
# RIVER TESTS
# ====================
echo "=========================================="
echo "RIVER TESTS"
echo "=========================================="
echo ""

run_test "22. Nut flush (AhKh on Qh9h3c2h5h) OOP - Opening action" \
    "AhKh" 0 "Qh9h3c2h5h" "CC|kPCC|"

run_test "23. Bluff catcher (AK on QJ982) IP - Facing river bet" \
    "AhKs" 1 "QdJh9c8s2c" "CC|kCkCk|P"

run_test "24. Missed draw (JT on K9234) OOP - After triple barrel" \
    "JhTs" 0 "Kd9h2c3s4d" "CC|PPPP|"

run_test "25. Two pair (AK on AK742) IP - Facing check after calling down" \
    "AhKs" 1 "AdKc7h4d2s" "CC|kCkCk|k"

run_test "26. Set (77 on 7K2Q5) OOP - After check-calling twice" \
    "7h7d" 0 "7cKh2dQs5c" "CC|kCkCk|"

run_test "27. Top pair weak kicker (A9 on AQ742) IP - Facing river bet" \
    "Ah9s" 1 "AdQh7c4s2c" "CC|kCkCk|P"

run_test "28. Nuts (straight with JT on 987KQ) OOP - After check-calling" \
    "JhTs" 0 "9d8c7hKdQs" "CC|kCkCk|"

# ====================
# SPECIAL SCENARIOS
# ====================
echo "=========================================="
echo "SPECIAL SCENARIOS"
echo "=========================================="
echo ""

run_test "29. All-in preflop (AA vs potential range)" \
    "AhAs" 0 "-" "CPA"

run_test "30. Pot committed (short stack after 3bet)" \
    "KhKs" 0 "-" "CPC"

run_test "31. Check-raise bluff spot (missed draw on river)" \
    "9h8h" 0 "AdKc7h4d2s" "CC|kCkCk|kP"

run_test "32. Thin value bet (AK on AK742)" \
    "AhKs" 0 "AdKc7h4d2s" "CC|PCPCC|"

run_test "33. Facing 4bet (JJ deciding vs aggression)" \
    "JhJs" 0 "-" "CPCP"

run_test "34. Donk bet decision (after checking flop OOP)" \
    "AhKs" 0 "AdQh7c4s" "CC|kkP|"

run_test "35. Squeeze spot (SB vs limp-raise)" \
    "AhQs" 0 "AdQh7c" "CPC|"

# ====================
# EDGE CASES
# ====================
echo "=========================================="
echo "EDGE CASES"
echo "=========================================="
echo ""

run_test "36. Dominated hand (AQ on AKx) facing aggression" \
    "AhQs" 0 "AdKc7h" "CPC|PP"

run_test "37. Flopped straight (67 on 589)" \
    "6h7s" 0 "5d8c9h" "CC|"

run_test "38. Backdoor flush gets there (AcKc on Qh9h3c2c5c)" \
    "AcKc" 1 "Qh9h3c2c5c" "CC|kCkCk|"

run_test "39. Paired board (AA on KKx)" \
    "AhAs" 0 "KdKc7h" "CPC|"

run_test "40. Four flush on board (AhKs on Qh9h3h2h)" \
    "AhKs" 0 "Qh9h3h2h" "CC|kCkCk|"

# ====================
# POSITION TESTS
# ====================
echo "=========================================="
echo "POSITION SPECIFIC TESTS"
echo "=========================================="
echo ""

run_test "41. BB defense vs SB open (wide range)" \
    "KhJs" 1 "-" "P"

run_test "42. SB squeeze vs limp-call (polarized)" \
    "AhKs" 0 "-" "CPC"

run_test "43. IP delayed cbet (after checking back flop)" \
    "AhKs" 1 "Qd7h3c2s" "CC|kkk|"

run_test "44. OOP check-raise (semi-bluff with equity)" \
    "JhTs" 0 "Qd9h7c" "CC|kP"

run_test "45. IP float (calling with intention to take pot later)" \
    "8h7h" 1 "Kd9h3c" "CC|PC"

# ====================
# SUMMARY
# ====================
echo "=========================================="
echo "TEST SUITE COMPLETE"
echo "=========================================="
echo ""
echo "Total tests run: 45"
echo ""
echo "Check outputs above for:"
echo "  - Reasonable strategy distributions (not all uniform)"
echo "  - Correct acting player and pot sizes"
echo "  - Proper handling of all streets"
echo "  - Logical decision-making (strong hands bet, weak hands fold)"
echo ""
echo "Expected patterns:"
echo "  - Premium hands: High betting/raising frequency"
echo "  - Weak hands: High folding frequency to aggression"
echo "  - Drawing hands: Mixed strategies with check-raises"
echo "  - Made hands: Value betting, defensive checking"
echo "  - Bluffs: Occasional aggression, mostly folding when caught"