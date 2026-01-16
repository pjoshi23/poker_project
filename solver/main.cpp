#include "nlh.h"
#include "solver_multiway.h"
#include "multiway.h"
#include <iostream>
#include <vector>

// Global for signal handling
volatile sig_atomic_t g_interrupted = 0;

void signal_handler(int signum) {
    std::cerr << "\nCaught signal " << signum << std::endl;
    g_interrupted = 1;
}

int main(int argc, char* argv[]) {
    std::cout << "=== No-Limit Hold'em Multiway MCCFR Solver ===" << std::endl;
    std::cout << std::endl;
    
    if (argc < 7) {
        std::cout << "Usage: ./nlh_solver <cards> <num_players> <position> <board> <history> <iterations>" << std::endl;
        std::cout << std::endl;
        std::cout << "Arguments:" << std::endl;
        std::cout << "  <cards>        Your hole cards (e.g., AhKs)" << std::endl;
        std::cout << "  <num_players>  2-9 players at the table" << std::endl;
        std::cout << "  <position>     0=SB, 1=BB, 2=UTG, ..., (n-1)=BTN" << std::endl;
        std::cout << "  <board>        Board cards or '-' for none" << std::endl;
        std::cout << "  <history>      Action history or '-' for none" << std::endl;
        std::cout << "  <iterations>   Number of MCCFR iterations" << std::endl;
        std::cout << std::endl;
        std::cout << "Position Guide:" << std::endl;
        std::cout << "  Heads-up (2):   0=SB/BTN, 1=BB" << std::endl;
        std::cout << "  6-max (6):      0=SB, 1=BB, 2=UTG, 3=MP, 4=CO, 5=BTN" << std::endl;
        std::cout << "  Full Ring (9):  0=SB, 1=BB, 2=UTG, 3=UTG+1, 4=MP, 5=MP+1, 6=LJ, 7=HJ, 8=BTN" << std::endl;
        std::cout << std::endl;
        std::cout << "Examples:" << std::endl;
        std::cout << "  ./nlh_solver AhKs 2 0 - - 10000              # Heads-up: AK in SB" << std::endl;
        std::cout << "  ./nlh_solver AhKs 6 5 - - 100000             # 6-max: AK on BTN" << std::endl;
        std::cout << "  ./nlh_solver QhQd 9 2 Ah9s2c - 50000         # 9-max: QQ UTG on flop" << std::endl;
        std::cout << "  ./nlh_solver 7h8h 6 4 6h9hTc CC|kP 20000     # 6-max CO: 78s on flop" << std::endl;
        return 0;
    }
    
    // Parse arguments
    std::string cards_str = argv[1];
    int num_players = std::stoi(argv[2]);
    int position = std::stoi(argv[3]);
    std::string board_str = argv[4];
    std::string history_str = argv[5];
    int iterations = std::stoi(argv[6]);
    
    // Validate num_players
    if (num_players < 2 || num_players > 9) {
        std::cerr << "Error: num_players must be 2-9" << std::endl;
        return 1;
    }
    
    // Validate position
    if (position < 0 || position >= num_players) {
        std::cerr << "Error: position must be 0 to " << (num_players - 1) << std::endl;
        return 1;
    }
    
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
    
    // Validate iterations
    if (iterations < 1) {
        std::cerr << "Error: Iterations must be positive" << std::endl;
        return 1;
    }
    
    // Setup signal handlers
    signal(SIGTERM, signal_handler);
    signal(SIGINT, signal_handler);
    
    // Run multiway solver
    MultiwaySolver solver;
    solver.solve_situation(card1, card2, num_players, position, board, history, iterations);
    
    return 0;
}