"""Line-by-line transcription of EdgeBatch's selection and settlement (EdgeBatch.py of its authors' public code,
lines 40-136 and 183-240), on Python sets and dicts as in the original, without its printing,
file reading and sleeping. The tests compare vbsim.edgebatch, which works on bitmasks, against it.

A combination is a list of (server, coverage set); rep[server] maps items to reputations;
timeliness[server] is the timeliness score; n_servers is len(edge_servers).
"""


def find_single_combination(pool, target, rep, beta):
    current_combo = []
    remaining_items = set(target)
    working_pool = list(pool)
    while remaining_items and working_pool:
        best_candidate = None
        best_score = -1
        for candidate in working_pool:
            delta = candidate[1].intersection(remaining_items)
            if not delta:
                continue
            rep_sum = sum(rep[candidate[0]].get(d, 1.0) for d in delta)
            score = beta * len(delta) + (1 - beta) * rep_sum
            if score > best_score:
                best_score = score
                best_candidate = candidate
        if best_candidate:
            current_combo.append(best_candidate)
            remaining_items -= best_candidate[1]
            working_pool.remove(best_candidate)
        else:
            break
    return current_combo if not remaining_items else None


def calculate_objective_score(combination, target, rep, timeliness, n_servers, beta):
    if not combination:
        return 0
    n_size = len(combination)
    h_score = 1.0 - (n_size - 1) / max(1, (n_servers - 1))
    avg_timeliness = sum(timeliness[s[0]] for s in combination) / n_size
    data_rep_sum = 0
    for item in target:
        candidates = [s[0] for s in combination if item in s[1]]
        if candidates:
            data_rep_sum += max(rep[s].get(item, 1.0) for s in candidates)
    r_score = (avg_timeliness + (data_rep_sum / len(target))) / 2.0
    return beta * h_score + (1 - beta) * r_score


def optimize_combination(combination, target, rep, timeliness, n_servers, beta):
    optimized = combination[:]
    target_set = set(target)
    changed = True
    while changed:
        changed = False
        for server in optimized:
            temp_combo = [s for s in optimized if s[0] != server[0]]
            covered_union = set()
            for s in temp_combo:
                covered_union.update(s[1])
            if target_set.issubset(covered_union):
                curr_score = calculate_objective_score(optimized, target, rep, timeliness, n_servers, beta)
                new_score = calculate_objective_score(temp_combo, target, rep, timeliness, n_servers, beta)
                if new_score > curr_score:
                    optimized = temp_combo
                    changed = True
                    break
    return optimized


def csa_main(responses, target, rep, timeliness, n_servers, beta, k_limit):
    top_combinations = []
    candidate_pool = [(sid, covered) for sid, covered in responses if covered]
    for _ in range(k_limit):
        raw_combo = find_single_combination(candidate_pool, target, rep, beta)
        if not raw_combo:
            break
        optimized_combo = optimize_combination(raw_combo, target, rep, timeliness, n_servers, beta)
        top_combinations.append(optimized_combo)
        used_ids = {s[0] for s in optimized_combo}
        candidate_pool = [c for c in candidate_pool if c[0] not in used_ids]
        if not candidate_pool:
            break
    top_combinations.sort(key=lambda c: calculate_objective_score(c, target, rep, timeliness, n_servers, beta),
                          reverse=True)
    return top_combinations


def assign_data_items(combination, target, rep):
    assignments = {s[0]: [] for s in combination}
    for item in target:
        candidates = [s for s in combination if item in s[1]]
        best_s = max(candidates, key=lambda s: rep[s[0]].get(item, 0))
        assignments[best_s[0]].append(item)
    return assignments


def apply_settlement(rep, last_verified, now, initiator, target, all_combos, success, match_idx,
                     inc=1.0, dec_mismatch=0.5, dec_initiator=1.0):
    """Returns updated copies of rep and last_verified (the original updates them in place)."""
    rep = {s: dict(r) for s, r in rep.items()}
    last_verified = dict(last_verified)
    if success:
        for d in target:
            rep[initiator][d] = min(rep[initiator].get(d, 1) + inc, 10)
        combo_match = all_combos[match_idx]
        assignments = assign_data_items(combo_match, target, rep)
        for s in combo_match:
            last_verified[s[0]] = now
            for d in assignments[s[0]]:
                rep[s[0]][d] = min(rep[s[0]].get(d, 1) + inc, 10)
        for i in range(match_idx):
            failed_combo = all_combos[i]
            assignments_f = assign_data_items(failed_combo, target, rep)
            for s in failed_combo:
                for d in assignments_f[s[0]]:
                    rep[s[0]][d] = max(rep[s[0]].get(d, 1) - dec_mismatch, 0)
    else:
        for d in target:
            rep[initiator][d] = max(rep[initiator].get(d, 1) - dec_initiator, 0)
    return rep, last_verified
