#include "nlh.h"
#include "solver_optimized.h"
#include <iostream>
#include <vector>

int main(int argc, char* argv[]) {
    std::cout << "=== No-Limit Hold'em MCCFR Solver ===" << std::endl;
    std::cout << std::endl;
    
    if (argc < 6) {
        std::cout << "Usage: ./nlh_solver <cards> <position> <board> <history> <iterations>" << std::endl;
        std::cout << std::endl;
        std::cout << "History format: Use | to separate betting rounds" << std::endl;
        std::cout << "  Actions: F=fold, k=check, C=call, q=25%, t=33%, h=50%, s=75%, P=pot, o=150%, A=allin" << std::endl;
        std::cout << std::endl;
        std::cout << "Examples:" << std::endl;
        std::cout << "  ./nlh_solver AhKs 0 - - 10000                # AK in SB, preflop" << std::endl;
        std::cout << "  ./nlh_solver AhKs 0 - C 10000                # AK in SB after completing to BB" << std::endl;
        std::cout << "  ./nlh_solver QhQd 1 Ah9s2c - 50000           # QQ in BB on flop, no action" << std::endl;
        std::cout << "  ./nlh_solver 7h8h 0 6h9hTc CC|k 20000        # 78s OOP, limped pot, checks flop" << std::endl;
        std::cout << "  ./nlh_solver 6h7h 0 AdKdQd CC|kP 10000       # 67s facing flop bet after limp" << std::endl;
        std::cout << "  ./nlh_solver AhKs 0 AdKdQd CPC|k 10000       # AK after 3bet pot, checks flop" << std::endl;
        return 0;
    }
    
    // Parse arguments
    std::string cards_str = argv[1];
    int position = std::stoi(argv[2]);
    std::string board_str = argv[3];
    std::string history_str = argv[4];
    int iterations = std::stoi(argv[5]);
    
    // Parse hero cards
    if (cards_str.length() < 4) {
        std::cerr << "Error: Cards must be 4 characters (e.g., AhKs)" << std::endl;
        return 1;
    }
    
    int card1 = parse_card(cards_str.substr(0, 2));
    int card2 = parse_card(cards_str.substr(2, 2));
    
    if (card1 == -1 || card2 == -1) {
        std::cerr << "Error: Invalid card format" << std::endl;
        return 1;
    }
    
    // Parse board
    std::vector<int> board;
    if (board_str != "-") {
        for (size_t i = 0; i + 1 < board_str.length(); i += 2) {
            int c = parse_card(board_str.substr(i, 2));
            if (c != -1) {
                board.push_back(c);
            }
        }
    }
    
    // Parse history
    std::string history = (history_str == "-") ? "" : history_str;
    
    // Validate
    if (position != 0 && position != 1) {
        std::cerr << "Error: Position must be 0 (SB) or 1 (BB)" << std::endl;
        return 1;
    }
    
    if (iterations < 1) {
        std::cerr << "Error: Iterations must be positive" << std::endl;
        return 1;
    }
    
    // Run solver
    // ...
    OptimizedMCCFRSolver solver;
    solver.solve_situation(card1, card2, position, board, history, iterations);
    
    return 0;
}