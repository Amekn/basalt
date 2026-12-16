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
    // The reporters' own start lines.  The later buffers are each mapped on every card with a context (a portable
    // buffer): #2875's per-card usage rose by the prompt split's images on all four cards.  What the start used to
    // charge was the RAM held for them (host_plan), sized for the largest chunk auto may read (65536 tokens) and for
    // one whole-model weight window per prompt stage; they page-lock their size at the chunk the serve start reads.
    // Flash-Next widths: n_embd 2560, four hyper-connection streams.
    const uint64_t ple_row = 2560 * 4, hand_row = 4 * 2560 * 4;
    const uint64_t widest = 4169 * MiB;   // layers 2-47's dense weights (#2875's holds less the rest of them)
    const uint64_t fp8 = 659 * MiB;       // the hyper-connection copies of every layer: the images' FP8 part, at most
    const uint64_t stage_slack = 256 + 256 * 1024 + 256;   // a stage image's arena rounding, slab and FP8 alignment
    // the prompt split's page-locked bytes (resident_plan, prompt_split): the PLE rows, the stages' images (the layers
    // past the second once), each stage's 256 MiB and staging rings, and two hand-off buffers per card that hands on
    auto peer_later = [&](uint64_t stages, uint64_t chunk) {
        return 2 * chunk * ple_row + widest + fp8 + stages * stage_slack +
               stages * (256 * MiB + 2 * chunk * hand_row + 2 * 4 * 8 * MiB);
    };
    // a layer split's: the PLE rows and two hand-off buffers on the main card and every stage but the last
    auto split_later = [&](uint64_t stages, uint64_t chunk) { return 2 * chunk * ple_row + stages * 2 * chunk * hand_row; };
    const uint64_t kondrin_budget = 103834 * MiB;   // 101.40 GiB on each of the four cards
    // #2875, gpu-mode peer, four cards: 1.49 GiB used on each; vmm2 charged 117.61 GiB of later buffers -> nothing
    {
        const uint64_t was = 30108 * MiB;   // 29.40 GiB held, on every card
        const HostPinAllowance old = host_pin_allowance(four_cards(kondrin_budget, 1523 * MiB, {true, true, true, true}),
                                                        total, was);
        require(old.limit == 0 && old.later / MiB == 4 * 30108, "#2875 peer: the held RAM charged left nothing (vmm2)");
        const uint64_t later = peer_later(3, 23040);   // its serve start read 23040-token chunks
        require(later > 11 * GiB && later < 12 * GiB, "#2875 peer: about 11.4 GiB page-locked later");
        const HostPinAllowance a = host_pin_allowance(four_cards(kondrin_budget, 1523 * MiB, {true, true, true, true}),
                                                      total, later);
        require(a.limit > 10 * GiB && a.limit < 11 * GiB, "#2875 peer: 10.48 GiB of the copy pinned on four cards");
        require(4 * a.limit + a.used + a.later + a.reserve + safety <= kondrin_budget, "#2875 peer: it fits the budget");
        require(a.limit < 24589 * MiB, "#2875 peer: under the registration refused on four contexts (vmm1)");
    }
    // #2875, layer split, four cards: 1.49 GiB used on each; vmm2 charged 65.00 GiB -> 5.59 GiB
    {
        const HostPinAllowance old = host_pin_allowance(four_cards(kondrin_budget, 1528 * MiB, {true, true, true, true}),
                                                        total, 16640 * MiB);
        require(old.free / (GiB / 100) == 2236 && old.limit / (GiB / 100) == 559, "#2875 split: vmm2's 22.36 and 5.59 GiB");
        const uint64_t later = split_later(3, 16896);   // the split's chunk cap
        const HostPinAllowance a = host_pin_allowance(four_cards(kondrin_budget, 1528 * MiB, {true, true, true, true}),
                                                      total, later);
        require(a.limit / (GiB / 100) == 1765, "#2875 split: 17.65 GiB on each of four cards");
        require(a.limit > (uint64_t) (15.7 * (double) GiB), "#2875 split: the whole 15.7 GiB RAM copy pinned");
        require(4 * a.limit + a.used + a.later + a.reserve + safety <= kondrin_budget, "#2875 split: it fits the budget");
        require(a.limit < (uint64_t) (43.74 * (double) GiB) / 2, "#2875 split: far under the 43.74 GiB that failed");
    }
    // #2350, gpu-mode peer, two cards, 127.01 GiB of RAM, budget 100.86 GiB (usage as on #2875's start of the same
    // pack): vmm1 registered 44.02 GiB on two contexts and served
    {
        const uint64_t budget2 = 103281 * MiB, total2 = (uint64_t) (127.01 * (double) GiB);
        const HostPinAllowance old = host_pin_allowance(four_cards(budget2, 1523 * MiB, {true, true}), total2,
                                                        2 * 65536 * ple_row + widest + 256 * MiB +
                                                            2 * 65536 * hand_row + 2 * 4 * 8 * MiB);
        const HostPinAllowance a =
            host_pin_allowance(four_cards(budget2, 1523 * MiB, {true, true}), total2, peer_later(1, 23040));
        require(old.limit / (GiB / 100) == 3428 && a.limit / (GiB / 100) == 3769, "#2350: 34.28 (vmm2) -> 37.69 GiB");
        require(a.limit < (uint64_t) (44.02 * (double) GiB), "#2350: under the 44.02 GiB vmm1 pinned");
        require(2 * a.limit + a.used + a.later + a.reserve + safety <= budget2, "#2350: it fits the budget");
    }
    // #2812 (two 16 GB cards, 61.41 GiB of RAM, budget 44.66 GiB), gpu-mode peer with no prompt split: the later
    // buffers are the PLE rows, held for 65536-token chunks (2.50 GiB on both cards); each card's usage below is what
    // the logged allowance leaves (Flash-Next NVFP4 16.97 GiB, UD-IQ3_XXS 17.11, GSQ-RCO IQ3_S 17.28)
    {
        const uint64_t budget3 = 45732 * MiB, total3 = (uint64_t) (61.41 * (double) GiB);
        const uint64_t was = 2 * 65536 * ple_row, now = 2 * 23040 * ple_row;   // a 23040-token serve chunk
        struct Case { uint64_t used; uint64_t vmm2, vmm3; uint64_t top_up; } cases[] = {
            {1529 * MiB, 1697, 1778, 0}, {1386 * MiB, 1711, 1792, (uint64_t) (9.06 * (double) GiB)},
            {1211 * MiB, 1728, 1809, (uint64_t) (8.61 * (double) GiB)}};
        for (const Case& c : cases) {
            const HostPinAllowance old = host_pin_allowance(four_cards(budget3, c.used, {true, true}), total3, was);
            const HostPinAllowance a = host_pin_allowance(four_cards(budget3, c.used, {true, true}), total3, now);
            require(old.limit / (GiB / 100) == c.vmm2 && a.limit / (GiB / 100) == c.vmm3, "#2812: the copy's allowance");
            require(2 * a.limit + a.used + a.later + a.reserve + safety <= budget3, "#2812: the copy fits the budget");
            // the copy mapped on both cards (vmm2's size): a portable arena after it may take 1.25 GiB, the PLE rows'
            // share; the IQ3 packs' RAM top-up (9.06, 8.61 GiB) page-locked on both cards overran the budget by 10 GiB
            // and the verify windows' capture failed: it stays ordinary memory now
            const HostPinAllowance after =
                host_pin_allowance(four_cards(budget3, c.used + old.limit, {true, true}), total3, 0);
            require(after.limit / (GiB / 100) == 125, "#2812: 1.25 GiB for a portable arena after the copy");
            require(c.top_up == 0 || (c.top_up > after.limit && 2 * (c.used + old.limit + c.top_up) > budget3),
                    "#2812: the IQ3 top-ups are over it, and over the budget");
        }
        // DeepSeek-V4.1-Flash split: its RAM tier is mapped on one of the two cards; half the RAM binds (27.71 GiB)
        const HostPinAllowance d = host_pin_allowance(four_cards(budget3, 1500 * MiB, {true, false}), total3, 0);
        require(d.mapping == 1 && d.limit == total3 / 2 - safety && d.limit / (GiB / 100) == 2770, "#2344: 27.71 GiB");
    }
    const std::string line = basalt::core::describe_host_pin_allowance(
        host_pin_allowance(four_cards(budget, used, {true, true, true, true}), total, 2928 * MiB));
    require(line.find("on 4 of 4 cards") != std::string::npos, "the log line names the cards");
    std::printf("%s\nhost pin allowance: ok\n", line.c_str());
    return 0;
}
