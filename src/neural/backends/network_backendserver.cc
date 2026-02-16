/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#include "neural/factory.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include "utils/exception.h"
#include "utils/logging.h"

namespace lczero {
namespace {

using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;

void AppendU32Le(uint32_t value, std::string* out);
uint32_t ReadU32Le(const std::string& s, size_t* offset);

void CloseSocket(SocketHandle fd) {
  if (fd == kInvalidSocket) return;
  close(fd);
}

void SetSocketTimeout(SocketHandle fd, int timeout_ms) {
  if (timeout_ms <= 0) return;
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

SocketHandle ConnectTcp(const std::string& host, int port, int timeout_ms) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  addrinfo* result = nullptr;
  const std::string port_str = std::to_string(port);
  const int gai_rc =
      getaddrinfo(host.c_str(), port_str.c_str(), &hints, &result);
  if (gai_rc != 0) {
    throw Exception("backendserver: getaddrinfo failed for " + host + ":" +
                    port_str);
  }

  SocketHandle sock = kInvalidSocket;
  for (addrinfo* rp = result; rp != nullptr; rp = rp->ai_next) {
    sock = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (sock == kInvalidSocket) continue;
    SetSocketTimeout(sock, timeout_ms);
    if (connect(sock, rp->ai_addr, static_cast<int>(rp->ai_addrlen)) == 0) {
      break;
    }
    CloseSocket(sock);
    sock = kInvalidSocket;
  }

  freeaddrinfo(result);

  if (sock == kInvalidSocket) {
    throw Exception("backendserver: failed to connect to " + host + ":" +
                    port_str);
  }
  return sock;
}

void SendAll(SocketHandle fd, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n =
        send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      throw Exception("backendserver: failed to send request.");
    }
    sent += static_cast<size_t>(n);
  }
}

std::string RecvAll(SocketHandle fd) {
  std::string response;
  std::array<char, 8192> buf{};
  while (true) {
    const ssize_t n = recv(fd, buf.data(), buf.size(), 0);
    if (n == 0) break;
    if (n < 0) {
      throw Exception("backendserver: failed to receive response.");
    }
    response.append(buf.data(), static_cast<size_t>(n));
  }
  return response;
}

std::string RecvExact(SocketHandle fd, size_t len) {
  std::string out;
  out.resize(len);
  size_t got = 0;
  while (got < len) {
    const ssize_t n = recv(fd, &out[got], len - got, 0);
    if (n <= 0) {
      throw Exception("backendserver: failed to receive payload.");
    }
    got += static_cast<size_t>(n);
  }
  return out;
}

int ParseStatusCode(const std::string& status_line) {
  const size_t first_space = status_line.find(' ');
  if (first_space == std::string::npos) return -1;
  const size_t second_space = status_line.find(' ', first_space + 1);
  const std::string code =
      status_line.substr(first_space + 1, second_space - first_space - 1);
  return std::atoi(code.c_str());
}

std::string HttpPost(const std::string& host, int port, const std::string& path,
                     int timeout_ms, const std::string& content_type,
                     const std::string& body) {
  SocketHandle sock = ConnectTcp(host, port, timeout_ms);
  try {
    std::string request;
    request.reserve(body.size() + 256);
    request.append("POST ");
    request.append(path);
    request.append(" HTTP/1.1\r\nHost: ");
    request.append(host);
    request.append(":");
    request.append(std::to_string(port));
    request.append("\r\nContent-Type: ");
    request.append(content_type);
    request.append("\r\nContent-Length: ");
    request.append(std::to_string(body.size()));
    request.append("\r\nConnection: close\r\n\r\n");
    request.append(body);

    SendAll(sock, request);
    std::string raw = RecvAll(sock);
    CloseSocket(sock);
    sock = kInvalidSocket;

    const size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string::npos) {
      throw Exception("backendserver: malformed HTTP response.");
    }
    const size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) {
      throw Exception("backendserver: malformed HTTP status line.");
    }
    const int status = ParseStatusCode(raw.substr(0, line_end));
    const std::string body = raw.substr(header_end + 4);
    if (status != 200) {
      throw Exception("backendserver: HTTP " + std::to_string(status) +
                      " response: " + body);
    }
    return body;
  } catch (...) {
    CloseSocket(sock);
    throw;
  }
}

std::string HttpPostJson(const std::string& host, int port,
                         const std::string& path, int timeout_ms,
                         const std::string& json_body) {
  return HttpPost(host, port, path, timeout_ms, "application/json", json_body);
}

std::string TcpRoundTripBinaryPersistent(const std::string& host, int port,
                                         int timeout_ms,
                                         const std::string& payload,
                                         SocketHandle* persistent_sock) {
  auto do_roundtrip = [&](SocketHandle sock) -> std::string {
    std::string framed;
    framed.reserve(4 + payload.size());
    AppendU32Le(static_cast<uint32_t>(payload.size()), &framed);
    framed.append(payload);
    SendAll(sock, framed);
    const std::string len_buf = RecvExact(sock, 4);
    size_t off = 0;
    const uint32_t resp_len = ReadU32Le(len_buf, &off);
    return RecvExact(sock, resp_len);
  };

  if (*persistent_sock == kInvalidSocket) {
    *persistent_sock = ConnectTcp(host, port, timeout_ms);
  }

  try {
    return do_roundtrip(*persistent_sock);
  } catch (...) {
    CloseSocket(*persistent_sock);
    *persistent_sock = kInvalidSocket;
    // Retry once with a fresh connection.
    *persistent_sock = ConnectTcp(host, port, timeout_ms);
    return do_roundtrip(*persistent_sock);
  }
}

void AppendFloatJson(float value, std::string* out) {
  if (value == 0.0f) {
    out->push_back('0');
    return;
  }
  char buf[32];
  const int n = std::snprintf(buf, sizeof(buf), "%.9g", value);
  out->append(buf, static_cast<size_t>(std::max(0, n)));
}

std::string BuildInferRequest(const std::vector<InputPlanes>& batch_inputs) {
  std::string body;
  body.reserve(batch_inputs.size() * 64 * kInputPlanes * 2 + 128);
  body.append("{\"x\":[");

  for (size_t sample_idx = 0; sample_idx < batch_inputs.size(); ++sample_idx) {
    const InputPlanes& sample = batch_inputs[sample_idx];
    if (sample.size() != kInputPlanes) {
      throw Exception("backendserver: expected " +
                      std::to_string(kInputPlanes) + " planes, got " +
                      std::to_string(sample.size()));
    }
    if (sample_idx != 0) body.push_back(',');
    body.push_back('[');
    for (int sq = 0; sq < 64; ++sq) {
      if (sq != 0) body.push_back(',');
      body.push_back('[');
      const uint64_t bit = 1ull << sq;
      for (int p = 0; p < kInputPlanes; ++p) {
        if (p != 0) body.push_back(',');
        const InputPlane& plane = sample[p];
        const float value = (plane.mask & bit) ? plane.value : 0.0f;
        AppendFloatJson(value, &body);
      }
      body.push_back(']');
    }
    body.push_back(']');
  }

  // Full policy is needed so LC0 can query logits for arbitrary legal moves.
  body.append("],\"return_full_policy\":true}");
  return body;
}

void AppendU32Le(uint32_t value, std::string* out) {
  char bytes[4];
  bytes[0] = static_cast<char>(value & 0xff);
  bytes[1] = static_cast<char>((value >> 8) & 0xff);
  bytes[2] = static_cast<char>((value >> 16) & 0xff);
  bytes[3] = static_cast<char>((value >> 24) & 0xff);
  out->append(bytes, sizeof(bytes));
}

void WriteU32LeTo(char* dst, uint32_t value) {
  dst[0] = static_cast<char>(value & 0xff);
  dst[1] = static_cast<char>((value >> 8) & 0xff);
  dst[2] = static_cast<char>((value >> 16) & 0xff);
  dst[3] = static_cast<char>((value >> 24) & 0xff);
}

void AppendU64Le(uint64_t value, std::string* out) {
  char bytes[8];
  for (int i = 0; i < 8; ++i) {
    bytes[i] = static_cast<char>((value >> (8 * i)) & 0xff);
  }
  out->append(bytes, sizeof(bytes));
}

void AppendF32Le(float value, std::string* out) {
  static_assert(sizeof(float) == sizeof(uint32_t), "Unexpected float size.");
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  AppendU32Le(bits, out);
}

uint32_t ReadU32Le(const std::string& s, size_t* offset) {
  if (*offset + 4 > s.size()) {
    throw Exception("backendserver: truncated binary payload.");
  }
  const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data() + *offset);
  *offset += 4;
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

float Fp16ToFloat(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      // Normalize subnormal.
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      out = sign | static_cast<uint32_t>((e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

uint16_t FloatToBf16(float value) {
  static_assert(sizeof(float) == sizeof(uint32_t), "Unexpected float size.");
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  // Round-to-nearest-even when truncating mantissa.
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

std::string BuildInferRequestBinary(const std::vector<InputPlanes>& batch_inputs) {
  // Format:
  // magic[4]="LBS1"
  // u32 batch, u32 planes
  // repeated (for each sample, each plane): u64 mask, f32 value
  std::string body;
  body.reserve(12 + batch_inputs.size() * kInputPlanes * (8 + 4));
  body.append("LBS1", 4);
  AppendU32Le(static_cast<uint32_t>(batch_inputs.size()), &body);
  AppendU32Le(static_cast<uint32_t>(kInputPlanes), &body);
  for (const auto& sample : batch_inputs) {
    if (sample.size() != kInputPlanes) {
      throw Exception("backendserver: expected " +
                      std::to_string(kInputPlanes) + " planes, got " +
                      std::to_string(sample.size()));
    }
    for (const auto& plane : sample) {
      AppendU64Le(plane.mask, &body);
      AppendF32Le(plane.value, &body);
    }
  }
  return body;
}

std::string BuildInferRequestBinaryDenseBf16(
    const std::vector<InputPlanes>& batch_inputs) {
  // Format:
  // magic[4]="LBB1"
  // u32 batch, u32 squares(64), u32 planes(112)
  // dense x[batch][64][112] bfloat16
  const size_t batch = batch_inputs.size();
  const size_t payload_vals = batch * 64 * kInputPlanes;
  std::vector<uint16_t> dense(payload_vals);
  for (size_t sample_idx = 0; sample_idx < batch; ++sample_idx) {
    const InputPlanes& sample = batch_inputs[sample_idx];
    if (sample.size() != kInputPlanes) {
      throw Exception("backendserver: expected " +
                      std::to_string(kInputPlanes) + " planes, got " +
                      std::to_string(sample.size()));
    }
    for (int sq = 0; sq < 64; ++sq) {
      const uint64_t bit = 1ull << sq;
      for (int p = 0; p < kInputPlanes; ++p) {
        const InputPlane& plane = sample[p];
        const float value = (plane.mask & bit) ? plane.value : 0.0f;
        dense[(sample_idx * 64 + static_cast<size_t>(sq)) * kInputPlanes + p] =
            FloatToBf16(value);
      }
    }
  }
  std::string body;
  body.resize(16 + payload_vals * sizeof(uint16_t));
  std::memcpy(&body[0], "LBB1", 4);
  WriteU32LeTo(&body[4], static_cast<uint32_t>(batch));
  WriteU32LeTo(&body[8], 64u);
  WriteU32LeTo(&body[12], static_cast<uint32_t>(kInputPlanes));
  std::memcpy(&body[16], dense.data(), payload_vals * sizeof(uint16_t));
  return body;
}

std::string BuildInferRequestBinaryDense(
    const std::vector<InputPlanes>& batch_inputs) {
  // Format:
  // magic[4]="LBD1"
  // u32 batch, u32 squares(64), u32 planes(112)
  // dense x[batch][64][112] float32
  const size_t batch = batch_inputs.size();
  const size_t payload_floats = batch * 64 * kInputPlanes;
  std::vector<float> dense(payload_floats);
  for (size_t sample_idx = 0; sample_idx < batch; ++sample_idx) {
    const InputPlanes& sample = batch_inputs[sample_idx];
    if (sample.size() != kInputPlanes) {
      throw Exception("backendserver: expected " +
                      std::to_string(kInputPlanes) + " planes, got " +
                      std::to_string(sample.size()));
    }
    for (int sq = 0; sq < 64; ++sq) {
      const uint64_t bit = 1ull << sq;
      for (int p = 0; p < kInputPlanes; ++p) {
        const InputPlane& plane = sample[p];
        const float value = (plane.mask & bit) ? plane.value : 0.0f;
        dense[(sample_idx * 64 + static_cast<size_t>(sq)) * kInputPlanes + p] =
            value;
      }
    }
  }
  std::string body;
  body.resize(16 + payload_floats * sizeof(float));
  std::memcpy(&body[0], "LBD1", 4);
  WriteU32LeTo(&body[4], static_cast<uint32_t>(batch));
  WriteU32LeTo(&body[8], 64u);
  WriteU32LeTo(&body[12], static_cast<uint32_t>(kInputPlanes));
  std::memcpy(&body[16], dense.data(), payload_floats * sizeof(float));
  return body;
}

void ParseInferResponseBinary(const std::string& payload, size_t expected_batch,
                              std::vector<float>* q, std::vector<float>* d,
                              std::vector<float>* policy_flat,
                              int* policy_stride) {
  // Format:
  // magic[4]="LBR2"
  // u32 batch, u32 policy_size, u32 flags
  // q[batch] f32
  // wdl_prob[batch][3] f32
  // policy[batch][policy_size] f32 or f16 (flags&1).
  bool policy_fp16 = false;
  size_t off = 0;
  if (payload.size() >= 16 && std::memcmp(payload.data(), "LBR2", 4) == 0) {
    off = 4;
  } else if (payload.size() >= 12 &&
             std::memcmp(payload.data(), "LBR1", 4) == 0) {
    off = 4;
  } else {
    throw Exception("backendserver: invalid binary response header.");
  }
  const uint32_t batch = ReadU32Le(payload, &off);
  const uint32_t pol_size = ReadU32Le(payload, &off);
  if (payload.size() >= 16 && std::memcmp(payload.data(), "LBR2", 4) == 0) {
    const uint32_t flags = ReadU32Le(payload, &off);
    policy_fp16 = (flags & 1u) != 0;
  }
  if (batch != expected_batch) {
    throw Exception("backendserver: binary response batch mismatch.");
  }
  const size_t need_q = static_cast<size_t>(batch) * sizeof(float);
  const size_t need_wdl = static_cast<size_t>(batch) * 3 * sizeof(float);
  const size_t pol_elem_count =
      static_cast<size_t>(batch) * static_cast<size_t>(pol_size);
  const size_t need_pol = pol_elem_count * (policy_fp16 ? 2 : sizeof(float));
  const size_t total_need = off + need_q + need_wdl + need_pol;
  if (payload.size() != total_need) {
    throw Exception("backendserver: binary response size mismatch.");
  }

  q->resize(batch);
  std::memcpy(q->data(), payload.data() + off, need_q);
  off += need_q;

  d->resize(batch);
  std::vector<float> wdl_flat(static_cast<size_t>(batch) * 3);
  std::memcpy(wdl_flat.data(), payload.data() + off, need_wdl);
  for (uint32_t i = 0; i < batch; ++i) {
    (*d)[i] = wdl_flat[static_cast<size_t>(i) * 3 + 1];
  }
  off += need_wdl;

  *policy_stride = static_cast<int>(pol_size);
  policy_flat->resize(pol_elem_count);
  if (policy_fp16) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(payload.data() + off);
    for (size_t i = 0; i < pol_elem_count; ++i) {
      const uint16_t h = static_cast<uint16_t>(src[2 * i]) |
                         (static_cast<uint16_t>(src[2 * i + 1]) << 8);
      (*policy_flat)[i] = Fp16ToFloat(h);
    }
  } else {
    std::memcpy(policy_flat->data(), payload.data() + off, need_pol);
  }
}

void SkipWs(const std::string& s, size_t* i) {
  while (*i < s.size() &&
         std::isspace(static_cast<unsigned char>(s[*i])) != 0) {
    ++(*i);
  }
}

size_t FindJsonKeyValueStart(const std::string& s, std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  const size_t key_pos = s.find(needle);
  if (key_pos == std::string::npos) {
    throw Exception("backendserver: response missing key \"" +
                    std::string(key) + "\".");
  }
  const size_t colon = s.find(':', key_pos + needle.size());
  if (colon == std::string::npos) {
    throw Exception("backendserver: malformed JSON around key \"" +
                    std::string(key) + "\".");
  }
  return colon + 1;
}

std::vector<float> ParseFloatArray1D(const std::string& s, size_t* i) {
  SkipWs(s, i);
  if (*i >= s.size() || s[*i] != '[') {
    throw Exception("backendserver: expected JSON array.");
  }
  ++(*i);

  std::vector<float> out;
  while (true) {
    SkipWs(s, i);
    if (*i >= s.size()) {
      throw Exception("backendserver: unterminated JSON array.");
    }
    if (s[*i] == ']') {
      ++(*i);
      break;
    }
    const char* begin = s.c_str() + *i;
    char* end = nullptr;
    const float value = std::strtof(begin, &end);
    if (end == begin) {
      throw Exception("backendserver: invalid number in JSON array.");
    }
    out.push_back(value);
    *i = static_cast<size_t>(end - s.c_str());
    SkipWs(s, i);
    if (*i >= s.size()) {
      throw Exception("backendserver: unterminated JSON array.");
    }
    if (s[*i] == ',') {
      ++(*i);
      continue;
    }
    if (s[*i] == ']') {
      ++(*i);
      break;
    }
    throw Exception("backendserver: malformed JSON array separator.");
  }
  return out;
}

std::vector<std::vector<float>> ParseFloatArray2D(const std::string& s,
                                                  size_t* i) {
  SkipWs(s, i);
  if (*i >= s.size() || s[*i] != '[') {
    throw Exception("backendserver: expected JSON 2D array.");
  }
  ++(*i);

  std::vector<std::vector<float>> out;
  while (true) {
    SkipWs(s, i);
    if (*i >= s.size()) {
      throw Exception("backendserver: unterminated JSON 2D array.");
    }
    if (s[*i] == ']') {
      ++(*i);
      break;
    }
    out.push_back(ParseFloatArray1D(s, i));
    SkipWs(s, i);
    if (*i >= s.size()) {
      throw Exception("backendserver: unterminated JSON 2D array.");
    }
    if (s[*i] == ',') {
      ++(*i);
      continue;
    }
    if (s[*i] == ']') {
      ++(*i);
      break;
    }
    throw Exception("backendserver: malformed JSON 2D array separator.");
  }
  return out;
}

std::vector<float> ParseArray1DByKey(const std::string& json,
                                     std::string_view key) {
  size_t idx = FindJsonKeyValueStart(json, key);
  return ParseFloatArray1D(json, &idx);
}

std::vector<std::vector<float>> ParseArray2DByKey(const std::string& json,
                                                  std::string_view key) {
  size_t idx = FindJsonKeyValueStart(json, key);
  return ParseFloatArray2D(json, &idx);
}

enum class Transport { kJson, kHttpBinary, kTcpBinary };
enum class BinaryInputMode { kSparse, kDense, kDenseBf16 };

Transport ParseTransport(std::string transport) {
  std::transform(transport.begin(), transport.end(), transport.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (transport == "json" || transport == "http_json") {
    return Transport::kJson;
  }
  if (transport == "binary" || transport == "http_binary") {
    return Transport::kHttpBinary;
  }
  if (transport == "tcp_binary" || transport == "binary_tcp") {
    return Transport::kTcpBinary;
  }
  throw Exception("backendserver: unknown transport \"" + transport +
                  "\", expected json, binary, or tcp_binary.");
}

BinaryInputMode ParseBinaryInputMode(std::string mode) {
  std::transform(mode.begin(), mode.end(), mode.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (mode == "sparse") return BinaryInputMode::kSparse;
  if (mode == "dense") return BinaryInputMode::kDense;
  if (mode == "dense_bf16" || mode == "bf16_dense" || mode == "bf16")
    return BinaryInputMode::kDenseBf16;
  throw Exception("backendserver: unknown binary_input \"" + mode +
                  "\", expected sparse, dense, or dense_bf16.");
}

class BackendServerComputation final : public NetworkComputation {
 public:
  BackendServerComputation(std::string host, int port, std::string path,
                           int timeout_ms, Transport transport,
                           BinaryInputMode binary_input_mode)
      : host_(std::move(host)),
        port_(port),
        path_(std::move(path)),
        timeout_ms_(timeout_ms),
        transport_(transport),
        binary_input_mode_(binary_input_mode) {}
  ~BackendServerComputation() override { CloseSocket(tcp_sock_); }

  void AddInput(InputPlanes&& input) override { inputs_.emplace_back(input); }

  void ComputeBlocking() override {
    q_.clear();
    d_.clear();
    policy_flat_.clear();
    policy_stride_ = 0;
    if (inputs_.empty()) return;

    const size_t batch = inputs_.size();
    if (transport_ == Transport::kHttpBinary || transport_ == Transport::kTcpBinary) {
      std::string request;
      if (binary_input_mode_ == BinaryInputMode::kDense) {
        request = BuildInferRequestBinaryDense(inputs_);
      } else if (binary_input_mode_ == BinaryInputMode::kDenseBf16) {
        request = BuildInferRequestBinaryDenseBf16(inputs_);
      } else {
        request = BuildInferRequestBinary(inputs_);
      }
      const std::string response = transport_ == Transport::kTcpBinary
                                       ? TcpRoundTripBinaryPersistent(
                                             host_, port_, timeout_ms_, request,
                                             &tcp_sock_)
                                       : HttpPost(host_, port_, path_,
                                                  timeout_ms_,
                                                  "application/octet-stream",
                                                  request);
      ParseInferResponseBinary(response, batch, &q_, &d_, &policy_flat_,
                               &policy_stride_);
    } else {
      const std::string request = BuildInferRequest(inputs_);
      const std::string response =
          HttpPostJson(host_, port_, path_, timeout_ms_, request);

      q_ = ParseArray1DByKey(response, "q");
      auto wdl_prob = ParseArray2DByKey(response, "value_wdl_prob");
      const auto policy_2d = ParseArray2DByKey(response, "policy_logits");

      if (q_.size() != batch || wdl_prob.size() != batch ||
          policy_2d.size() != batch) {
        throw Exception("backendserver: response batch mismatch.");
      }

      d_.resize(batch);
      policy_stride_ = policy_2d.empty() ? 0 : static_cast<int>(policy_2d[0].size());
      policy_flat_.reserve(batch * static_cast<size_t>(std::max(0, policy_stride_)));
      for (size_t i = 0; i < batch; ++i) {
        if (wdl_prob[i].size() < 3) {
          throw Exception("backendserver: invalid WDL shape in response.");
        }
        if (static_cast<int>(policy_2d[i].size()) != policy_stride_) {
          throw Exception("backendserver: inconsistent policy row size.");
        }
        d_[i] = wdl_prob[i][1];
        policy_flat_.insert(policy_flat_.end(), policy_2d[i].begin(),
                            policy_2d[i].end());
      }
    }
  }

  int GetBatchSize() const override { return static_cast<int>(inputs_.size()); }

  float GetQVal(int sample) const override { return q_.at(sample); }

  float GetDVal(int sample) const override { return d_.at(sample); }

  float GetPVal(int sample, int move_id) const override {
    if (move_id < 0 || move_id >= policy_stride_) {
      return -10000.0f;
    }
    const size_t idx =
        static_cast<size_t>(sample) * static_cast<size_t>(policy_stride_) +
        static_cast<size_t>(move_id);
    return policy_flat_.at(idx);
  }

  float GetMVal(int /*sample*/) const override { return 0.0f; }

 private:
  std::string host_;
  int port_;
  std::string path_;
  int timeout_ms_;
  Transport transport_;
  BinaryInputMode binary_input_mode_;
  std::vector<InputPlanes> inputs_;
  std::vector<float> q_;
  std::vector<float> d_;
  std::vector<float> policy_flat_;
  int policy_stride_ = 0;
  SocketHandle tcp_sock_ = kInvalidSocket;
};

class BackendServerNetwork final : public Network {
 public:
  explicit BackendServerNetwork(const OptionsDict& options)
      : host_(options.GetOrDefault<std::string>("host", "127.0.0.1")),
        port_(options.GetOrDefault<int>("port", 19191)),
        transport_(
            ParseTransport(options.GetOrDefault<std::string>("transport", "json"))),
        binary_input_mode_(ParseBinaryInputMode(
            options.GetOrDefault<std::string>("binary_input", "dense"))),
        path_(options.GetOrDefault<std::string>(
            "path", transport_ == Transport::kJson ? "/infer" : "/infer_bin")),
        timeout_ms_(options.GetOrDefault<int>("timeout_ms", 120000)),
        threads_(std::max(1, options.GetOrDefault<int>("threads", 1))),
        runs_on_cpu_(options.GetOrDefault<bool>("runs_on_cpu", false)),
        mini_batch_size_(
            std::max(1, options.GetOrDefault<int>("batch_size", 256))),
        capabilities_{
            static_cast<pblczero::NetworkFormat::InputFormat>(
                options.GetOrDefault<int>(
                    "input_mode",
                    pblczero::NetworkFormat::INPUT_CLASSICAL_112_PLANE)),
            pblczero::NetworkFormat::OUTPUT_WDL,
            pblczero::NetworkFormat::MOVES_LEFT_NONE} {
    if (path_.empty() || path_[0] != '/') {
      path_ = "/" + path_;
    }
  }

  std::unique_ptr<NetworkComputation> NewComputation() override {
    return std::make_unique<BackendServerComputation>(
        host_, port_, path_, timeout_ms_, transport_, binary_input_mode_);
  }

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }

  int GetThreads() const override { return threads_; }

  bool IsCpu() const override { return runs_on_cpu_; }

  int GetMiniBatchSize() const override { return mini_batch_size_; }

 private:
  std::string host_;
  int port_;
  Transport transport_;
  BinaryInputMode binary_input_mode_;
  std::string path_;
  int timeout_ms_;
  int threads_;
  bool runs_on_cpu_;
  int mini_batch_size_;
  NetworkCapabilities capabilities_;
};

}  // namespace

std::unique_ptr<Network> MakeBackendServerNetwork(
    const std::optional<WeightsFile>& /*weights*/, const OptionsDict& options) {
  return std::make_unique<BackendServerNetwork>(options);
}

REGISTER_NETWORK("backendserver", MakeBackendServerNetwork, 1)

}  // namespace lczero
