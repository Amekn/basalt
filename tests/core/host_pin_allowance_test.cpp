// The Windows pin allowance (host_pin_allowance): a range of host memory mapped on N cards is charged N times against
// one non-local budget, and each mapping card's own usage stays under half the RAM.  CPU only: the readings are given.
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;

void require(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); std::exit(1); }
}

// Four cards of one box, each mapping `per_card_used` already, the range mapped on the cards in `maps`.
std::vector<basalt::core::HostPinCard> four_cards(uint64_t budget, uint64_t per_card_used, std::vector<bool> maps) {
    std::vector<basalt::core::HostPinCard> cards;
    for (bool m : maps) cards.push_back({budget, per_card_used, m});
    return cards;
}
}  // namespace

int main() {
    using basalt::core::HostPinAllowance;
    using basalt::core::host_pin_allowance;
    // #2875's box: four 16 GB cards, 127.69 GiB of RAM.  The non-local budget is the one a 128 GiB Windows box reports
    // (99.58 GiB, #2770's log); each card maps the token embedding (644 MiB) and the loader's staging (257 MiB) already.
    const uint64_t total = (uint64_t) (127.69 * (double) GiB);
    const uint64_t budget = 101970 * MiB, used = 920 * MiB;
    const uint64_t safety = 3072 * MiB, reserve = basalt::platform::pin_reserve(budget);
    require(reserve == budget / 20, "the reserve is 5% of the budget");

    // peer: the RAM copy is read by the main card, the three peer cards and the prompt split on them; the prompt
    // split's three images (0.95 GiB each) are made after it, on every card
    {
        const uint64_t later = 2928 * MiB;
        const HostPinAllowance a = host_pin_allowance(four_cards(budget, used, {true, true, true, true}), total, later);
        require(a.cards == 4 && a.mapping == 4, "peer: four cards map the copy");
        require(a.used == 4 * used && a.later == 4 * later, "peer: every card's usage and later buffers count");
        require(a.free == budget - 4 * used - reserve - 4 * later - safety, "peer: the budget's free part");
        require(a.limit == a.free / 4 && a.limit == 20554055680ull, "peer: a quarter of it (19.14 GiB)");
        require(4 * a.limit + a.used + a.later + a.reserve + safety <= budget, "peer: four mappings fit the budget");
        // what failed on the box: 56.73 GiB (registered up to 24589 MiB on four cards), and a 24.99 GiB budget
        require(a.limit < 24589 * MiB && a.limit < (uint64_t) (24.99 * (double) GiB), "peer: below the walls seen");
        // one card's reading alone allows far more: the per-card room is not what binds four mappings
        require(a.card == 65331821281ull && a.card > (uint64_t) (56.73 * (double) GiB), "peer: one card's room");
    }
    // split: the stages on the other three cards read the copy too; the staging buffers are the later ones
    {
        const uint64_t later = 256 * MiB;
        const HostPinAllowance a = host_pin_allowance(four_cards(budget, used, {true, true, true, true}), total, later);
        require(a.mapping == 4 && a.limit == 23355850752ull, "split: a quarter of the free budget (21.75 GiB)");
        require(a.limit < (uint64_t) (43.74 * (double) GiB), "split: under the 43.74 GiB that failed on four cards");
        require(4 * a.limit + a.used + a.later + a.reserve + safety <= budget, "split: four mappings fit the budget");
    }
    // a range on the main card alone (one card in use): half the RAM binds, as before the budget was shared
    {
        const HostPinAllowance a = host_pin_allowance(four_cards(budget, used, {true}), total, 0);
        require(a.cards == 1 && a.mapping == 1, "one card");
        require(a.limit == a.card && a.card == total / 2 - safety, "one card: half the RAM less the safety");
    }
    // a range on the main card while three more cards hold contexts: their usage and later buffers count, not the range
    {
        const HostPinAllowance a =
            host_pin_allowance(four_cards(budget, used, {true, false, false, false}), total, 2928 * MiB);
        require(a.mapping == 1 && a.share == a.free, "a range on one card of four takes the free budget once");
        require(a.limit == a.card, "and its own card's room binds it");
    }
    // a card with no budget (an integrated adapter) sets none; no readings: unknown
    {
        std::vector<basalt::core::HostPinCard> cards = four_cards(budget, used, {true, true});
        cards.push_back({0, 5 * GiB, true});
        const HostPinAllowance a = host_pin_allowance(cards, total, 0);
        require(a.cards == 2 && a.mapping == 2 && a.used == 2 * used, "a card with no budget is left out");
        require(host_pin_allowance({}, total, 0).cards == 0 && host_pin_allowance({}, total, 0).limit == 0, "no readings");
    }
    // an exhausted budget leaves nothing, never a wrapped figure
    {
        const HostPinAllowance a = host_pin_allowance(four_cards(8 * GiB, 4 * GiB, {true, true}), total, 0);
        require(a.free == 0 && a.limit == 0, "usage past the budget leaves nothing");
    }
    const std::string line = basalt::core::describe_host_pin_allowance(
        host_pin_allowance(four_cards(budget, used, {true, true, true, true}), total, 2928 * MiB));
    require(line.find("on 4 of 4 cards") != std::string::npos, "the log line names the cards");
    std::printf("%s\nhost pin allowance: ok\n", line.c_str());
    return 0;
}
