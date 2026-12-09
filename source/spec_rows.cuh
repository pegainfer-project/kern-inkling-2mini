// SPDX-License-Identifier: Apache-2.0
// Rows per sequence in a DSpark round (anchor + drafts). Build with -DDSPARK_BLOCK=<n>; default 8.
#pragma once

#ifndef DSPARK_BLOCK
#define DSPARK_BLOCK 8
#endif

constexpr int kSpecRows = DSPARK_BLOCK;
static_assert(kSpecRows >= 2, "a round verifies the anchor plus at least one draft");

constexpr int spec_log2(int n) { return n <= 1 ? 0 : 1 + spec_log2(n >> 1); }
constexpr bool kSpecRowsPow2 = (kSpecRows & (kSpecRows - 1)) == 0;
constexpr int kSpecRowsShift = spec_log2(kSpecRows);

// Macros rather than inline functions: with -lineinfo, inlined helpers perturb scheduling, and the shift forms
// keep the 8-row kernels SASS-identical to their hand-written `>> 3` / `& 7` / `<< 3` originals.
#define SPEC_SEQ_OF(row) (kSpecRowsPow2 ? ((row) >> kSpecRowsShift) : ((row) / kSpecRows))
#define SPEC_ROW_IN_SEQ(row) (kSpecRowsPow2 ? ((row) & (kSpecRows - 1)) : ((row) % kSpecRows))
#define SPEC_FIRST_ROW(seq) (kSpecRowsPow2 ? ((seq) << kSpecRowsShift) : ((seq) * kSpecRows))
