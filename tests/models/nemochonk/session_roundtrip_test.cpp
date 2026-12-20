#include <cstring>
// session_roundtrip_test.cpp — a session image survives the round trip.
//
// One session forwards a 600-token prompt, the test saves its image
// (Model::SessionBytes / SaveSession), then both the original session and a
// fresh session restored from that image (Model::RestoreSession) generate the
// next 32 greedy tokens. The tokens must be identical: the image covers the
// residual streams, every sparse block's K/V and indexer rows, every
// delta-rule block's convolution and delta state, and the prediction block's
// own rows and counters.
//
// Usage: nemochonk_session_roundtrip_test [model.gguf]  (skips 77 without one)

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/models/nemochonk/engine.hpp"

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  } else {
    std::cout << "ok: " << what << '\n';
  }
}

std::uint32_t Argmax(const std::vector<float>& logits) {
  std::uint32_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) {
      best = static_cast<std::uint32_t>(i);
    }
  }
  return best;
}

/// Greedy continuation of `count` tokens from the session's current state.
bool Continue(superroc::models::nemochonk::Session& session,
              std::uint32_t first, std::uint32_t count,
              std::vector<std::uint32_t>* out, std::string* error) {
  superroc::models::nemochonk::ForwardOutput result;
  std::uint32_t token = first;
  out->clear();
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t one[1] = {token};
    if (!session.Forward({one, 1}, &result, false, error)) {
      return false;
    }
    token = Argmax(result.logits);
    out->push_back(token);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path =
      argc > 1 ? argv[1] : std::getenv("SUPERROC_NEMOCHONK_MODEL");
  if (path == nullptr || *path == '\0') {
    std::cout << "skip: no model path\n";
    return 77;
  }
  std::string error;
  std::shared_ptr<superroc::models::nemochonk::Model> model =
      superroc::models::nemochonk::Model::Load(path, {}, &error);
  if (model == nullptr) {
    std::cerr << "load: " << error << '\n';
    return 1;
  }

  if (const char* flag = std::getenv("SUPERROC_NEMO_LAST_DENSE");
      flag && flag[0] == '1' && !flag[1]) {
    // The first request requires all prompt rows, the second only the
    // frontier. Compare both outputs and a continuation after all state.
    constexpr std::uint32_t n = 4352;
    auto trial = model->CreateSession(n + 8, &error);
    if (!trial) {
      std::cerr << error << '\n';
      return 1;
    }
    std::vector<std::uint32_t> tokens(n);
    for (unsigned i = 0; i < n; ++i)
      tokens[i] = 1000 + (i * 37) % 30000;
    using superroc::models::nemochonk::ForwardOutput;
    ForwardOutput full, trimmed, next_full, next_trimmed;
    if (!trial->Forward(tokens, &full, true, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    const auto next = Argmax(full.logits);
    if (!trial->Forward({&next, 1}, &next_full, false, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    trial->Reset();
    if (!trial->Forward(tokens, &trimmed, false, &error) ||
        !trial->Forward({&next, 1}, &next_trimmed, false, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    auto same = [](const auto& x, const auto& y) {
      return !x.empty() && x.size() == y.size() &&
             std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
    };
    Check(trimmed.rows.empty() && full.rows.size() == n * full.hidden.size() &&
              same(full.logits, trimmed.logits) &&
              same(full.hidden, trimmed.hidden),
          "terminal FFN exact prompt logits and hidden state");
    Check(same(next_full.logits, next_trimmed.logits) &&
              same(next_full.hidden, next_trimmed.hidden),
          "terminal FFN exact continuation after reset");
  }

  if (const char* flag = std::getenv("SUPERROC_NEMO_DEVICE_PRIME");
      flag && flag[0] == '1' && !flag[1]) {
    using namespace superroc::models::nemochonk;
    auto trial = model->CreateSession(5000, &error);
    if (!trial)
      return 1;
    std::vector<std::uint32_t> input(4609);
    for (unsigned j = 0; j < input.size(); ++j)
      input[j] = 1000 + (j * 479) % 30000;
    std::vector<std::uint8_t> ref;
    std::vector<ForwardOutput> expected;
    DraftOutput baseline;
    for (int direct : {0, 1}) {
      trial->Reset();
      std::vector<float> previous;
      std::size_t pos = 0;
      unsigned index = 0;
      for (unsigned n : {4096u, 257u, 256u}) {
        auto part = std::span<const std::uint32_t>(input).subspan(pos, n);
        ForwardOutput result;
        auto boundary = [&] {
          return previous.empty() ||
                 trial->PrimeMtp(previous, part.first(1), &error);
        };
        if (!direct) {
          if (!trial->Forward(part, &result, true, &error) || !boundary() ||
              !trial->PrimeMtp(std::span<const float>(result.rows)
                                   .first((n - 1) * result.hidden.size()),
                               part.subspan(1), &error))
            return 1;
          result.rows.clear();
          expected.push_back(result);
        } else {
          int calls = 0;
          if (!boundary() ||
              !trial->ForwardPrimed(part, &result, [&] { ++calls; }, &error))
            return 1;
          Check(calls == 1 && result.rows.empty() &&
                    result.logits == expected[index].logits &&
                    result.hidden == expected[index].hidden,
                "device MTP chunk matches host logits and hidden");
        }
        previous = result.hidden;
        pos += n;
        ++index;
        Check(trial->Position() == pos && trial->MtpRows() == pos - 1,
              "MTP chunk boundary positions");
      }
      std::vector<std::uint8_t> image(model->SessionBytes(*trial));
      model->SaveSession(*trial, image);
      DraftOutput next;
      if (!trial->Draft(previous, 1234, &next, &error))
        return 1;
      if (!direct) {
        ref = std::move(image);
        baseline = std::move(next);
      } else {
        Check(!ref.empty() && ref == image,
              "device MTP full session byte match");
        Check(next.logits == baseline.logits && next.hidden == baseline.hidden,
              "device MTP first draft after three chunks");
      }
    }
  }

  const std::uint32_t kContext = 1024;
  const std::size_t kPromptTokens = 600;
  const std::uint32_t kGenerated = 32;

  std::shared_ptr<superroc::models::nemochonk::Session> a =
      model->CreateSession(kContext, &error);
  if (a == nullptr) {
    std::cerr << "create: " << error << '\n';
    return 1;
  }
  std::vector<std::uint32_t> prompt(kPromptTokens);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<std::uint32_t>(1000 + (i * 37) % 30000);
  }
  superroc::models::nemochonk::ForwardOutput prefill;
  if (!a->Forward(prompt, &prefill, true, &error)) {
    std::cerr << "prefill: " << error << '\n';
    return 1;
  }
  Check(a->Position() == kPromptTokens, "position after the prompt");

  const auto next_ids = std::span<const std::uint32_t>(prompt).subspan(1);
  Check(!a->PrimeMtp({}, next_ids, &error) && a->MtpRows() == 0,
        "bad prime shape rejected without changing cache");
  if (!a->PrimeMtp(std::span<const float>(prefill.rows)
                       .first(next_ids.size() * prefill.hidden.size()),
                   next_ids, &error)) {
    std::cerr << "prime: " << error << '\n';
    return 1;
  }
  Check(a->MtpRows() == kPromptTokens - 1, "batched prime length");

  const std::size_t bytes = model->SessionBytes(*a);
  std::cout << "session bytes: " << bytes << " for " << a->Position()
            << " tokens\n";
  Check(bytes > 0, "the image has a size");
  std::vector<std::uint8_t> image(bytes);
  model->SaveSession(*a, image);

  std::vector<std::uint32_t> from_a;
  if (!Continue(*a, Argmax(prefill.logits), kGenerated, &from_a, &error)) {
    std::cerr << "continue a: " << error << '\n';
    return 1;
  }

  std::shared_ptr<superroc::models::nemochonk::Session> b =
      model->CreateSession(kContext, &error);
  if (b == nullptr) {
    std::cerr << "create b: " << error << '\n';
    return 1;
  }
  try {
    model->RestoreSession(*b, image);
  } catch (const std::exception& e) {
    std::cerr << "restore: " << e.what() << '\n';
    return 1;
  }
  Check(b->Position() == kPromptTokens, "position after the restore");
  Check(b->MtpRows() == kPromptTokens - 1,
        "the prediction block's rows after the restore");

  std::vector<std::uint32_t> from_b;
  // The restored session is where session a was before its continuation,
  // so it continues from the same first token, not from a's first output.
  if (!Continue(*b, Argmax(prefill.logits), kGenerated, &from_b, &error)) {
    std::cerr << "continue b: " << error << '\n';
    return 1;
  }

  std::size_t same = 0;
  for (std::size_t i = 0; i < from_a.size(); ++i) {
    if (from_a[i] == from_b[i]) {
      ++same;
    }
  }
  std::cout << "greedy tokens identical: " << same << " / " << kGenerated
            << '\n';
  Check(same == kGenerated, "the next 32 greedy tokens are identical");

  // A server warms a session, then resets or restores it before reuse.
  // Run verification twice on the same owner to exercise the pointer table.
  for (int n = 0; n < 2; ++n) {
    model->RestoreSession(*b, image);
    superroc::models::nemochonk::VerifyOutput verified;
    if (!b->Verify(std::span<const std::uint32_t>(from_a).first(3), &verified,
                   &error, false) ||
        !b->CommitVerify(1, &error)) {
      std::cerr << "verify after restore: " << error << '\n';
      return 1;
    }
    Check(verified.argmax.size() == 3 && verified.argmax.front() == from_a[1],
          "verified token survives restore");
    b->Reset();
  }

  // Both leaf orders must produce the same selected row, next logits
  // and cache as a linear verify. Also exercise a rejected fork.
  for (unsigned prefix : {1u, 2u}) {
    for (unsigned choice : {0u, 1u, 2u}) {
      model->RestoreSession(*a, image);
      model->RestoreSession(*b, image);
      std::vector<std::uint32_t> path(from_a.begin(),
                                      from_a.begin() + prefix + 1);
      auto fork = path;
      fork.push_back((path.back() + 1) % 30000);
      if (choice == 2)
        std::swap(fork[prefix], fork.back());
      const unsigned accepted = choice ? prefix : 0;
      const unsigned leaf = accepted + (choice == 2);
      superroc::models::nemochonk::VerifyOutput linear, branched;
      if (!a->Verify(path, &linear, &error) ||
          !b->Verify(fork, &branched, &error, true, true) ||
          !a->CommitVerify(accepted, &error) ||
          !b->CommitVerify(accepted, &error, choice == 2, true)) {
        std::cerr << "fork: " << error << '\n';
        return 1;
      }
      const size_t vocab = prefill.logits.size();
      Check(std::equal(linear.logits.begin() + accepted * vocab,
                       linear.logits.begin() + (accepted + 1) * vocab,
                       branched.logits.begin() + leaf * vocab),
            "selected leaf has identical full logits");
      std::vector<float> retained;
      Check(b->ReadPrior(&retained) && retained.size() == vocab &&
                std::equal(retained.begin(), retained.end(),
                           linear.logits.begin() + accepted * vocab),
            "retained target distribution survives commit");
      Check(a->Position() == b->Position(), "fork position");
      superroc::models::nemochonk::ForwardOutput left, right;
      const auto next =
          std::span<const std::uint32_t>(from_a).subspan(accepted + 1, 1);
      if (!a->Forward(next, &left, false, &error) ||
          !b->Forward(next, &right, false, &error))
        return 1;
      Check(left.logits == right.logits && left.hidden == right.hidden,
            "forward after fork matches linear state");
    }
  }
  // A chain with multiple device-selected IDs should agree with a
  // sequence of one-step proposals on the same prediction prefix.
  model->RestoreSession(*a, image);
  model->RestoreSession(*b, image);
  std::vector<unsigned> ids;
  if (!a->DraftChainTokens(prefill.hidden, from_a[0], 3, &ids, &error))
    return 1;
  superroc::models::nemochonk::DraftOutput draft;
  auto h = prefill.hidden;
  Check(ids.size() == 4, "three-step device chain");
  for (unsigned i = 1; i < ids.size(); ++i) {
    if (!b->Draft(h, ids[i - 1], &draft, &error))
      return 1;
    Check(ids[i] == Argmax(draft.logits), "chained GPU argmax");
    h = draft.hidden;
  }

  if (g_failures != 0) {
    std::cout << "session_roundtrip_test: FAIL (" << g_failures << ")\n";
    return 1;
  }
  std::cout << "session_roundtrip_test: PASS\n";
  return 0;
}
