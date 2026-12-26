#include "src/core/speculative/wide_check.hpp"

#include <cstdlib>
#include <iostream>

#include "src/models/gemma4/copy_check.hpp"

using superroc::speculative::CopyRecord;
using superroc::speculative::WideCheck;

namespace {
void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}
}  // namespace

int main() {
  const WideCheck cheap{.cost = 1.2}, step{.cost = 1.85}, dear{.cost = 3.3};
  CopyRecord record;
  Check(record.Pays({}, 47, 7), "a cost nobody measured decides nothing");
  Check(record.Pays(cheap, 15, 7) && record.Pays(step, 47, 7),
        "a reply that has not copied yet is trusted a little");
  Check(!record.Pays(dear, 47, 7), "a dear pass has to be earned");
  Check(!record.Pays(step, 9, 7), "two tokens more are not worth a step");
  Check(record.Pays({.cost = 1.35}, 15, 7) && !record.Pays({.cost = 2}, 15, 7),
        "twice the tokens for a third more time, not for twice the time");

  // An edited file: long stretches that stand, broken now and then.
  for (int i = 0; i < 4; ++i)
    record.Add(7, 7);
  Check(!record.Pays(dear, 47, 7), "a repeated sentence is not enough");
  for (int i = 0; i < 5; ++i)
    record.Add(7, 7);
  Check(record.Pays(dear, 47, 7), "nine copies that stood are");
  record.Add(47, 30);
  Check(record.Pays(dear, 47, 7), "one break in a file does not undo that");

  // A page that takes up short phrases: nothing long pays.
  CopyRecord phrases;
  for (int i = 0; i < 20; ++i)
    phrases.Add(7, 4);
  Check(!phrases.Pays(dear, 47, 7) && !phrases.Pays(step, 47, 7),
        "short phrases stay in the short pass");
  // Then the file comes: the copy at hand speaks for itself.
  for (int i = 0; i < 9; ++i)
    phrases.Add(7, 7);
  Check(phrases.Pays(dear, 47, 7), "a long run counts more than the past");
  phrases.End();
  Check(!phrases.Pays(dear, 47, 7), "until it ends");
  phrases.Reset();
  Check(phrases.Survival() == CopyRecord{}.Survival(), "a new request");

  // The 27B dense check: a new request takes the middle length.
  CopyRecord fresh;
  const WideCheck dense{.cost = 2.3, .middle = 15, .middle_cost = 1.2};
  Check(fresh.Width(dense, 47, 7) == 15, "a new request takes the middle");
  // After 40 copied tokens that stood it takes the long check.
  fresh.Add(40, 40);
  Check(fresh.Width(dense, 47, 7) == 47, "stood copies take the long check");
  // After three breaks in a row it is back at the middle or at few.
  fresh.Add(47, 0);
  fresh.Add(47, 0);
  fresh.Add(47, 0);
  const std::size_t back = fresh.Width(dense, 47, 7);
  Check(back == 15 || back == 7, "breaks fall back to the middle or few");
  // Without a middle nothing changes.
  for (const double cost : {1.2, 1.85, 2.3, 3.3}) {
    const WideCheck plain{.cost = cost};
    for (std::size_t count = 8; count <= 47; ++count) {
      const std::size_t want =
          record.Pays(plain, count, 7) ? count : std::size_t{7};
      Check(record.Width(plain, count, 7) == want, "no middle keeps old rule");
    }
  }
  // Gemma 4: 48 rows once a copy has held, a step's sixteen before that or
  // when the reply breaks its copies.
  Check(superroc::models::gemma4::CopyRows() == 48, "Gemma 4 checks 48 rows");
  for (const bool routed : {false, true}) {
    const WideCheck check = superroc::models::gemma4::CopyCheckCost(routed, 48);
    CopyRecord reply;
    reply.Add(40, 40);
    Check(reply.Width(check, 47, 7) == 47, "a copy that held is checked long");
    Check(reply.Width(check, 12, 7) <= 12, "no longer than the copy");
    for (int i = 0; i < 6; ++i)
      reply.Add(15, 1);
    Check(reply.Width(check, 47, 7) < 47, "broken copies are not");
    Check(superroc::models::gemma4::CopyCheckCost(routed, 16).middle == 0,
          "sixteen rows leave no middle");
  }
  // More tokens are never worth less, and never more than their number.
  double last = 0;
  for (std::size_t count = 0; count <= 64; ++count) {
    const double worth = record.Worth(count);
    Check(worth >= last && worth <= static_cast<double>(count) + 1, "worth");
    last = worth;
  }
  std::cout << "All wide check tests passed\n";
  return 0;
}
