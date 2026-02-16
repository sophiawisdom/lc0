#include <algorithm>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "chess/position.h"
#include "chess/board.h"
#include "neural/encoder.h"
#include "proto/net.pb.h"

namespace {

using lczero::Move;
using lczero::MoveList;
using lczero::Position;
using lczero::PositionHistory;

int ParseInputFormat(const std::string& s) {
  // Accept either an integer enum value or a known name.
  if (!s.empty() && std::all_of(s.begin(), s.end(), ::isdigit)) {
    return std::stoi(s);
  }
  if (s == "classical" || s == "INPUT_CLASSICAL_112_PLANE") return 1;
  if (s == "castling" || s == "INPUT_112_WITH_CASTLING_PLANE") return 2;
  if (s == "canonical" || s == "INPUT_112_WITH_CANONICALIZATION") return 3;
  if (s == "canonical_hecto" ||
      s == "INPUT_112_WITH_CANONICALIZATION_HECTOPLIES") {
    return 4;
  }
  if (s == "canonical_v2" || s == "INPUT_112_WITH_CANONICALIZATION_V2") {
    return 5;
  }
  throw std::runtime_error("unknown input format: " + s);
}

}  // namespace

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();

  if (argc < 2) {
    std::cerr
        << "Usage: " << argv[0]
        << " '<fen>' [input_format=2] [chess960=0|1]\n"
        << "Examples:\n"
        << "  " << argv[0]
        << " 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'\n"
        << "  " << argv[0]
        << " '<fen>' INPUT_112_WITH_CASTLING_PLANE 0\n";
    return 2;
  }

  const std::string fen = argv[1];
  const int input_format =
      (argc >= 3) ? ParseInputFormat(argv[2]) : 2;  // castling-plane default
  const bool chess960 = (argc >= 4) ? (std::stoi(argv[3]) != 0) : false;

  const auto input_fmt =
      static_cast<pblczero::NetworkFormat::InputFormat>(input_format);
  PositionHistory history;
  history.Reset(Position::FromFen(fen));
  const int transform = lczero::TransformForPosition(input_fmt, history);
  const auto& board = history.Last().GetBoard();
  MoveList moves = board.GenerateLegalMoves();

  std::vector<std::pair<std::string, int>> rows;
  rows.reserve(moves.size());
  for (const Move& m : moves) {
    Move out = m;
    if (board.flipped()) out.Flip();
    rows.emplace_back(out.ToString(chess960),
                      lczero::MoveToNNIndex(m, transform));
  }
  std::sort(rows.begin(), rows.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  std::cout << "fen=" << fen << "\n";
  std::cout << "input_format=" << input_format << "\n";
  std::cout << "transform=" << transform << "\n";
  std::cout << "legal_moves=" << rows.size() << "\n";
  for (const auto& [uci, idx] : rows) {
    std::cout << uci << " " << idx << "\n";
  }
  return 0;
}
