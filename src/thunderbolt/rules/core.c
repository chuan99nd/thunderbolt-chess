/*
 * Xiangqi rules core: board, move generation, check, game end, perft.
 *
 * Squares are 0..89, sq = rank * 9 + file. Rank 0 is Red's back rank, file 0
 * is file "a". A piece is type | colour << 3, with Red = 0 and Black = 1.
 * A move is from | to << 7 inside this file and from * 90 + to at the API.
 *
 * The last section is the bulk interface: packed positions and the replay of
 * stored games, for callers that hand over whole arrays (the data module).
 *
 * Build with -DTB_DEBUG for work counters and self-checks. Without it they
 * compile to nothing, so the release build pays no cost for them.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { KING = 1, ADVISOR, ELEPHANT, HORSE, ROOK, CANNON, PAWN };
enum { RED = 0, BLACK = 1 };
enum { TB_MAX_PLY = 1024, TB_MAX_MOVES = 128, TB_RULE_LIMIT = 100 };

/* Outcome and reason, packed by tb_outcome as outcome | reason << 4. */
enum { ONGOING = 0, RED_WINS = 1, BLACK_WINS = 2, DRAW = 3 };
enum {
    R_NONE = 0,
    R_CHECKMATE,
    R_STALEMATE,
    R_PERPETUAL_CHECK,
    R_REPETITION,
    R_MOVE_LIMIT,
    R_INSUFFICIENT_MATERIAL,
};

typedef uint16_t Move;
#define FROM(m) ((m) & 127)
#define TO(m) ((m) >> 7)
#define MOVE(f, t) ((Move)((f) | ((t) << 7)))
#define COLOR(pc) ((pc) >> 3)
#define TYPE(pc) ((pc) & 7)
#define PIECE(type, color) ((uint8_t)((type) | ((color) << 3)))

typedef struct {
    uint64_t key;
    Move move;          /* the move that led to this state; 0 at the root */
    uint16_t rule;      /* plies since the last capture */
    uint8_t captured;
    uint8_t check;      /* side to move is in check; set at the root and by tb_push */
} State;

typedef struct {
    uint8_t board[90];
    uint8_t king[2];
    uint8_t turn;
    uint8_t root_turn;
    uint32_t root_fullmove;
    uint32_t ply;
    State st[TB_MAX_PLY];
} Pos;

/* ---- debug instrumentation ------------------------------------------- */

enum {
    C_NODES,
    C_GEN_CALLS,
    C_PSEUDO_MOVES,
    C_LEGAL_MOVES,
    C_LEGALITY_TESTS,
    C_ATTACK_TESTS,
    C_MAKES,
    C_CAPTURES,
    C_SELF_CHECKS,
    C_SELF_CHECK_FAILURES,
    C_COUNT
};

#ifdef TB_DEBUG
static uint64_t counters[C_COUNT];
#define CNT(i) (counters[i]++)
#define CNT_ADD(i, n) (counters[i] += (uint64_t)(n))
#else
#define CNT(i) ((void)0)
#define CNT_ADD(i, n) ((void)0)
#endif

int tb_debug_enabled(void) {
#ifdef TB_DEBUG
    return 1;
#else
    return 0;
#endif
}

int tb_counter_count(void) { return C_COUNT; }

void tb_counters(uint64_t *out) {
#ifdef TB_DEBUG
    memcpy(out, counters, sizeof counters);
#else
    memset(out, 0, C_COUNT * sizeof(uint64_t));
#endif
}

void tb_counters_reset(void) {
#ifdef TB_DEBUG
    memset(counters, 0, sizeof counters);
#endif
}

/* ---- tables ----------------------------------------------------------- */

static uint8_t RANK_OF[90], FILE_OF[90];
static uint8_t KING_N[90], KING_T[90][4];
static uint8_t ADV_N[90], ADV_T[90][4];
static uint8_t ELE_N[90], ELE_T[90][4][2];     /* eye, to */
static uint8_t HORSE_N[90], HORSE_T[90][8][2]; /* leg, to */
static uint8_t HATT_N[90], HATT_T[90][8][2];   /* leg, from: horses attacking sq */
static uint8_t PAWN_N[2][90], PAWN_T[2][90][3];
static uint64_t ZOBRIST[16][90], ZOBRIST_SIDE;
static const int8_t STEP[4] = {-1, 1, -9, 9};
static uint8_t START_BOARD[90];
static const uint8_t BACK_RANK[9] = {ROOK, HORSE, ELEPHANT, ADVISOR, KING,
                                     ADVISOR, ELEPHANT, HORSE, ROOK};

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int on_board(int r, int f) { return r >= 0 && r < 10 && f >= 0 && f < 9; }
static int in_palace(int r, int f) { return f >= 3 && f <= 5 && (r <= 2 || r >= 7); }

__attribute__((constructor)) static void init_tables(void) {
    static const int ORTH[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
    static const int DIAG[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    /* horse: leg direction (orthogonal), then the two targets beyond it */
    static const int HORSE[8][4] = {
        {1, 0, 2, 1},  {1, 0, 2, -1},  {-1, 0, -2, 1}, {-1, 0, -2, -1},
        {0, 1, 1, 2},  {0, 1, -1, 2},  {0, -1, 1, -2}, {0, -1, -1, -2},
    };
    for (int sq = 0; sq < 90; sq++) {
        int r = sq / 9, f = sq % 9;
        RANK_OF[sq] = (uint8_t)r;
        FILE_OF[sq] = (uint8_t)f;
        for (int d = 0; d < 4; d++) {
            int r2 = r + ORTH[d][0], f2 = f + ORTH[d][1];
            if (in_palace(r, f) && on_board(r2, f2) && in_palace(r2, f2))
                KING_T[sq][KING_N[sq]++] = (uint8_t)(r2 * 9 + f2);
            r2 = r + DIAG[d][0], f2 = f + DIAG[d][1];
            if (in_palace(r, f) && on_board(r2, f2) && in_palace(r2, f2))
                ADV_T[sq][ADV_N[sq]++] = (uint8_t)(r2 * 9 + f2);
            r2 = r + 2 * DIAG[d][0], f2 = f + 2 * DIAG[d][1];
            /* an elephant never crosses the river: both ends in one half */
            if (on_board(r2, f2) && (r < 5) == (r2 < 5)) {
                int n = ELE_N[sq]++;
                ELE_T[sq][n][0] = (uint8_t)((r + DIAG[d][0]) * 9 + f + DIAG[d][1]);
                ELE_T[sq][n][1] = (uint8_t)(r2 * 9 + f2);
            }
        }
        for (int d = 0; d < 8; d++) {
            int r2 = r + HORSE[d][2], f2 = f + HORSE[d][3];
            if (!on_board(r2, f2)) continue;
            int n = HORSE_N[sq]++;
            HORSE_T[sq][n][0] = (uint8_t)((r + HORSE[d][0]) * 9 + f + HORSE[d][1]);
            HORSE_T[sq][n][1] = (uint8_t)(r2 * 9 + f2);
            /* seen from the target, the leg is the horse's own neighbour */
            int leg_r = r2 - HORSE[d][0], leg_f = f2 - HORSE[d][1];
            n = HATT_N[sq]++;
            HATT_T[sq][n][0] = (uint8_t)(leg_r * 9 + leg_f);
            HATT_T[sq][n][1] = (uint8_t)(r2 * 9 + f2);
        }
        for (int c = 0; c < 2; c++) {
            int fwd = c == RED ? 1 : -1;
            int crossed = c == RED ? r >= 5 : r <= 4;
            if (on_board(r + fwd, f)) PAWN_T[c][sq][PAWN_N[c][sq]++] = (uint8_t)(sq + 9 * fwd);
            if (crossed && f > 0) PAWN_T[c][sq][PAWN_N[c][sq]++] = (uint8_t)(sq - 1);
            if (crossed && f < 8) PAWN_T[c][sq][PAWN_N[c][sq]++] = (uint8_t)(sq + 1);
        }
    }
    for (int f = 0; f < 9; f++) {
        START_BOARD[f] = PIECE(BACK_RANK[f], RED);
        START_BOARD[81 + f] = PIECE(BACK_RANK[f], BLACK);
        if (f % 2 == 0) {
            START_BOARD[27 + f] = PIECE(PAWN, RED);
            START_BOARD[54 + f] = PIECE(PAWN, BLACK);
        }
        if (f == 1 || f == 7) {
            START_BOARD[18 + f] = PIECE(CANNON, RED);
            START_BOARD[63 + f] = PIECE(CANNON, BLACK);
        }
    }
    uint64_t seed = 0x7468756E646572ULL; /* fixed: keys are stable across runs */
    for (int pc = 0; pc < 16; pc++)
        for (int sq = 0; sq < 90; sq++) ZOBRIST[pc][sq] = splitmix64(&seed);
    ZOBRIST_SIDE = splitmix64(&seed);
}

/* ---- make, unmake, attack test ---------------------------------------- */

static inline void ray_limits(int sq, int lim[4]) {
    lim[0] = FILE_OF[sq];
    lim[1] = 8 - FILE_OF[sq];
    lim[2] = RANK_OF[sq];
    lim[3] = 9 - RANK_OF[sq];
}

#ifdef TB_DEBUG
static void self_check(const Pos *p) {
    uint64_t key = p->turn == BLACK ? ZOBRIST_SIDE : 0;
    int kings[2] = {-1, -1}, bad = 0;
    for (int sq = 0; sq < 90; sq++) {
        int pc = p->board[sq];
        if (!pc) continue;
        key ^= ZOBRIST[pc][sq];
        if (TYPE(pc) == KING) kings[COLOR(pc)] = sq;
    }
    bad |= key != p->st[p->ply].key;
    bad |= kings[RED] != p->king[RED] || kings[BLACK] != p->king[BLACK];
    CNT(C_SELF_CHECKS);
    if (bad) CNT(C_SELF_CHECK_FAILURES);
}
#else
#define self_check(p) ((void)0)
#endif

static inline void make(Pos *p, Move m) {
    int from = FROM(m), to = TO(m);
    uint8_t pc = p->board[from], cap = p->board[to];
    State *prev = &p->st[p->ply], *st = &p->st[++p->ply];
    uint64_t key = prev->key ^ ZOBRIST[pc][from] ^ ZOBRIST[pc][to] ^ ZOBRIST_SIDE;
    if (cap) key ^= ZOBRIST[cap][to];
    st->key = key;
    st->move = m;
    st->captured = cap;
    st->rule = cap ? 0 : (uint16_t)(prev->rule + 1);
    p->board[to] = pc;
    p->board[from] = 0;
    if (TYPE(pc) == KING) p->king[COLOR(pc)] = (uint8_t)to;
    p->turn ^= 1;
    CNT(C_MAKES);
    if (cap) CNT(C_CAPTURES);
    self_check(p);
}

static inline void unmake(Pos *p) {
    State *st = &p->st[p->ply--];
    int from = FROM(st->move), to = TO(st->move);
    uint8_t pc = p->board[to];
    p->board[from] = pc;
    p->board[to] = st->captured;
    if (TYPE(pc) == KING) p->king[COLOR(pc)] = (uint8_t)from;
    p->turn ^= 1;
    self_check(p);
}

/* Is `side`'s king attacked? */
static int in_check(const Pos *p, int side) {
    const uint8_t *b = p->board;
    int k = p->king[side], enemy = side ^ 1;
    int lim[4];
    CNT(C_ATTACK_TESTS);
    ray_limits(k, lim);
    for (int d = 0; d < 4; d++) {
        int t = k, seen = 0;
        for (int i = 0; i < lim[d]; i++) {
            t += STEP[d];
            int pc = b[t];
            if (!pc) continue;
            if (!seen) {
                /* the enemy king attacks along a file: flying general */
                if (pc == PIECE(ROOK, enemy) || (pc == PIECE(KING, enemy) && d >= 2)) return 1;
                seen = 1;
            } else {
                if (pc == PIECE(CANNON, enemy)) return 1;
                break;
            }
        }
    }
    for (int i = 0; i < HATT_N[k]; i++)
        if (b[HATT_T[k][i][1]] == PIECE(HORSE, enemy) && !b[HATT_T[k][i][0]]) return 1;
    uint8_t pawn = PIECE(PAWN, enemy);
    int ahead = side == RED ? k + 9 : k - 9;
    if (ahead >= 0 && ahead < 90 && b[ahead] == pawn) return 1;
    if (FILE_OF[k] > 0 && b[k - 1] == pawn) return 1;
    if (FILE_OF[k] < 8 && b[k + 1] == pawn) return 1;
    return 0;
}

/* ---- move generation -------------------------------------------------- */

static int gen_pseudo(const Pos *p, Move *out) {
    const uint8_t *b = p->board;
    int us = p->turn, n = 0;
#define TRY(to)                                                                \
    do {                                                                       \
        int to_ = (to), pc_ = b[to_];                                          \
        if (!pc_ || COLOR(pc_) != us) out[n++] = MOVE(sq, to_);                \
    } while (0)
    for (int sq = 0; sq < 90; sq++) {
        int pc = b[sq];
        if (!pc || COLOR(pc) != us) continue;
        switch (TYPE(pc)) {
        case KING:
            for (int i = 0; i < KING_N[sq]; i++) TRY(KING_T[sq][i]);
            break;
        case ADVISOR:
            for (int i = 0; i < ADV_N[sq]; i++) TRY(ADV_T[sq][i]);
            break;
        case ELEPHANT:
            for (int i = 0; i < ELE_N[sq]; i++)
                if (!b[ELE_T[sq][i][0]]) TRY(ELE_T[sq][i][1]);
            break;
        case HORSE:
            for (int i = 0; i < HORSE_N[sq]; i++)
                if (!b[HORSE_T[sq][i][0]]) TRY(HORSE_T[sq][i][1]);
            break;
        case PAWN:
            for (int i = 0; i < PAWN_N[us][sq]; i++) TRY(PAWN_T[us][sq][i]);
            break;
        case ROOK:
        case CANNON: {
            int lim[4], cannon = TYPE(pc) == CANNON;
            ray_limits(sq, lim);
            for (int d = 0; d < 4; d++) {
                int t = sq, i = 0;
                for (; i < lim[d]; i++) {
                    t += STEP[d];
                    if (b[t]) break;
                    out[n++] = MOVE(sq, t);
                }
                if (i == lim[d]) continue;
                if (!cannon) {
                    if (COLOR(b[t]) != us) out[n++] = MOVE(sq, t);
                    continue;
                }
                /* a cannon captures the first piece beyond its screen */
                for (i++; i < lim[d]; i++) {
                    t += STEP[d];
                    if (!b[t]) continue;
                    if (COLOR(b[t]) != us) out[n++] = MOVE(sq, t);
                    break;
                }
            }
            break;
        }
        }
    }
#undef TRY
    CNT(C_GEN_CALLS);
    CNT_ADD(C_PSEUDO_MOVES, n);
    return n;
}

static int gen_legal(Pos *p, Move *out) {
    Move pseudo[TB_MAX_MOVES];
    int us = p->turn, n = 0, m = gen_pseudo(p, pseudo);
    for (int i = 0; i < m; i++) {
        make(p, pseudo[i]);
        CNT(C_LEGALITY_TESTS);
        if (!in_check(p, us)) out[n++] = pseudo[i];
        unmake(p);
    }
    CNT_ADD(C_LEGAL_MOVES, n);
    return n;
}

static uint64_t perft(Pos *p, int depth) {
    Move moves[TB_MAX_MOVES];
    int n = gen_legal(p, moves);
    CNT(C_NODES);
    if (depth <= 1) return (uint64_t)n;
    uint64_t total = 0;
    for (int i = 0; i < n; i++) {
        make(p, moves[i]);
        total += perft(p, depth - 1);
        unmake(p);
    }
    return total;
}

/* ---- FEN -------------------------------------------------------------- */

static const char PIECE_CHARS[] = " KABNRCP";

enum { WAITING_SIDE_IN_CHECK = -6 };

/* Completes a root whose board, kings and turn are set. Returns 0, -5 or -6. */
static int finish_root(Pos *p, long clock, long fullmove) {
    if (clock < 0 || clock > 60000 || fullmove < 1) return -5;
    p->root_turn = p->turn;
    p->root_fullmove = (uint32_t)fullmove;
    uint64_t key = p->turn == BLACK ? ZOBRIST_SIDE : 0;
    for (int sq = 0; sq < 90; sq++)
        if (p->board[sq]) key ^= ZOBRIST[p->board[sq]][sq];
    p->st[0].key = key;
    p->st[0].rule = (uint16_t)clock;
    /* the side that just moved may not have left its king attacked */
    if (in_check(p, p->turn ^ 1)) return WAITING_SIDE_IN_CHECK;
    p->st[0].check = (uint8_t)in_check(p, p->turn);
    return 0;
}

/* Returns 0, or a negative code naming what is wrong with the text. */
int tb_set_fen(Pos *p, const char *fen) {
    memset(p, 0, offsetof(Pos, st) + sizeof(State));
    int kings[2] = {0, 0}, rank = 9, file = 0;
    const char *s = fen;
    for (; *s && *s != ' '; s++) {
        char c = *s;
        if (c == '/') {
            if (file != 9 || rank == 0) return -1;
            rank--, file = 0;
        } else if (c >= '1' && c <= '9') {
            file += c - '0';
            if (file > 9) return -1;
        } else {
            int color = c >= 'a' ? BLACK : RED, type = 0;
            switch (c & ~32) {
            case 'K': type = KING; break;
            case 'A': type = ADVISOR; break;
            case 'B': case 'E': type = ELEPHANT; break;
            case 'N': case 'H': type = HORSE; break;
            case 'R': type = ROOK; break;
            case 'C': type = CANNON; break;
            case 'P': type = PAWN; break;
            default: return -2;
            }
            if (file > 8) return -1;
            int sq = rank * 9 + file++;
            p->board[sq] = PIECE(type, color);
            if (type == KING) p->king[color] = (uint8_t)sq, kings[color]++;
        }
    }
    if (rank != 0 || file != 9) return -1;
    if (kings[RED] != 1 || kings[BLACK] != 1) return -3;
    while (*s == ' ') s++;
    if (*s == 'w' || *s == 'r') p->turn = RED;
    else if (*s == 'b') p->turn = BLACK;
    else return -4;
    s++;
    /* two unused fields, then the capture clock and the move number */
    long clock = 0, fullmove = 1;
    for (int field = 0; field < 2; field++) {
        while (*s == ' ') s++;
        while (*s && *s != ' ') s++;
    }
    char *end;
    while (*s == ' ') s++;
    if (*s) clock = strtol(s, &end, 10), s = end;
    while (*s == ' ') s++;
    if (*s) fullmove = strtol(s, &end, 10);
    return finish_root(p, clock, fullmove);
}

/* Writes the position as text; `out` needs room for 128 bytes. */
void tb_get_fen(const Pos *p, char *out) {
    char *o = out;
    for (int r = 9; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 9; f++) {
            int pc = p->board[r * 9 + f];
            if (!pc) {
                empty++;
                continue;
            }
            if (empty) *o++ = (char)('0' + empty), empty = 0;
            char c = PIECE_CHARS[TYPE(pc)];
            *o++ = COLOR(pc) == BLACK ? (char)(c | 32) : c;
        }
        if (empty) *o++ = (char)('0' + empty);
        if (r) *o++ = '/';
    }
    uint32_t moved = p->ply + (p->root_turn == BLACK);
    uint32_t fullmove = p->root_fullmove + moved / 2;
    *o++ = ' ';
    *o++ = p->turn == RED ? 'w' : 'b';
    memcpy(o, " - - ", 5), o += 5;
    char num[12];
    for (int k = 0; k < 2; k++) {
        uint32_t v = k == 0 ? p->st[p->ply].rule : fullmove;
        int len = 0;
        do num[len++] = (char)('0' + v % 10), v /= 10;
        while (v);
        while (len) *o++ = num[--len];
        if (k == 0) *o++ = ' ';
    }
    *o = 0;
}

/* ---- API -------------------------------------------------------------- */

static inline uint16_t to_api(Move m) { return (uint16_t)(FROM(m) * 90 + TO(m)); }

size_t tb_pos_size(void) { return sizeof(Pos); }
int tb_turn(const Pos *p) { return p->turn; }
uint32_t tb_ply(const Pos *p) { return p->ply; }
uint64_t tb_key(const Pos *p) { return p->st[p->ply].key; }
int tb_in_check(const Pos *p) { return in_check(p, p->turn); }
int tb_piece_at(const Pos *p, int sq) { return p->board[sq]; }
uint64_t tb_perft(Pos *p, int depth) { return depth <= 0 ? 1 : perft(p, depth); }

int tb_legal_moves(Pos *p, uint16_t *out) {
    Move moves[TB_MAX_MOVES];
    int n = gen_legal(p, moves);
    for (int i = 0; i < n; i++) out[i] = to_api(moves[i]);
    return n;
}

/* Plays a move. Returns 0, -1 if it is not legal, -2 if the game is too long. */
int tb_push(Pos *p, uint16_t api_move) {
    Move moves[TB_MAX_MOVES], m = MOVE(api_move / 90, api_move % 90);
    if (p->ply >= TB_MAX_PLY - 64) return -2;
    int n = gen_legal(p, moves), found = 0;
    for (int i = 0; i < n; i++) found |= moves[i] == m;
    if (!found) return -1;
    make(p, m);
    p->st[p->ply].check = (uint8_t)in_check(p, p->turn);
    return 0;
}

/* Takes back the last move. Returns -1 at the root. */
int tb_pop(Pos *p) {
    if (!p->ply) return -1;
    unmake(p);
    return 0;
}

static int insufficient_material(const Pos *p) {
    for (int sq = 0; sq < 90; sq++) {
        int type = TYPE(p->board[sq]);
        if (type == HORSE || type == ROOK || type == CANNON || type == PAWN) return 0;
    }
    return 1;
}

/*
 * Third occurrence of the position, counted back to the last capture. A side
 * that gave check on every one of its moves since the first occurrence loses;
 * if both or neither did, the game is drawn. Returns 0 when nothing repeats.
 */
static int repetition(const Pos *p) {
    const State *st = &p->st[p->ply];
    int end = st->rule < p->ply ? st->rule : (int)p->ply;
    if (end < 4) return ONGOING;
    int mover = p->turn ^ 1, seen = 0;
    int mover_checks = st[0].check && st[-2].check;
    int other_checks = st[-1].check && st[-3].check;
    for (int back = 4; back <= end; back += 2) {
        mover_checks &= st[-back].check;
        if (st[-back].key == st->key && ++seen == 2) {
            if (mover_checks == other_checks) return DRAW | R_REPETITION << 4;
            int checker = mover_checks ? mover : mover ^ 1;
            return (checker == RED ? BLACK_WINS : RED_WINS) | R_PERPETUAL_CHECK << 4;
        }
        if (back + 1 <= end) other_checks &= st[-back - 1].check;
    }
    return ONGOING;
}

/* Outcome of the game at this position, as outcome | reason << 4. */
int tb_outcome(Pos *p) {
    Move moves[TB_MAX_MOVES];
    int winner_if_lost = p->turn == RED ? BLACK_WINS : RED_WINS;
    if (!gen_legal(p, moves))
        return winner_if_lost | (in_check(p, p->turn) ? R_CHECKMATE : R_STALEMATE) << 4;
    if (p->st[p->ply].rule >= TB_RULE_LIMIT) return DRAW | R_MOVE_LIMIT << 4;
    if (insufficient_material(p)) return DRAW | R_INSUFFICIENT_MATERIAL << 4;
    return repetition(p);
}

/* ---- bulk interface: packed positions --------------------------------- */

/*
 * A packed position is 13 bytes plus one nibble per piece:
 *   bytes 0-11  bit sq (bit sq % 8 of byte sq / 8) is set where a piece
 *               stands; bit 90 is set when Black is to move
 *   byte 12     plies since the last capture, capped at 255
 *   then        the pieces in square order, 4 bits each, low nibble first
 * At most 32 pieces, so at most 29 bytes. The move number is not kept.
 */
enum { TB_PACKED_HEAD = 13, TB_PACKED_MAX = 29 };

/* The board and its two counters: all a stored game needs to be replayed. */
typedef struct {
    uint8_t board[90];
    uint8_t turn;
    uint8_t rule;
} Lite;

/* The occupancy bits: squares 0-63 in *lo, 64-89 in *hi. Little-endian hosts. */
static inline void packed_occupancy(const uint8_t *in, uint64_t *lo, uint32_t *hi) {
    memcpy(lo, in, 8);
    memcpy(hi, in + 8, 4);
    *hi &= 0x03FFFFFFu;
}

static inline int packed_pieces(const uint8_t *in) {
    uint64_t lo;
    uint32_t hi;
    packed_occupancy(in, &lo, &hi);
    return __builtin_popcountll(lo) + __builtin_popcount(hi);
}

/* Bytes written, or -1 when the board holds more than 32 pieces. */
int tb_pack(const Pos *p, uint8_t *out) {
    unsigned rule = p->st[p->ply].rule;
    int n = 0;
    memset(out, 0, TB_PACKED_MAX);
    for (int sq = 0; sq < 90; sq++) {
        uint8_t pc = p->board[sq];
        if (!pc) continue;
        if (n == 32) return -1;
        out[sq >> 3] |= (uint8_t)(1u << (sq & 7));
        out[TB_PACKED_HEAD + (n >> 1)] |= (uint8_t)(pc << ((n & 1) * 4));
        n++;
    }
    if (p->turn == BLACK) out[11] |= 1u << 2;
    out[12] = (uint8_t)(rule > 255 ? 255 : rule);
    return TB_PACKED_HEAD + (n + 1) / 2;
}

/* Bytes read, or -1 when the bytes are not a packed position. */
static inline int unpack_lite(const uint8_t *in, Lite *s) {
    uint64_t lo;
    uint32_t hi;
    packed_occupancy(in, &lo, &hi);
    int n = __builtin_popcountll(lo) + __builtin_popcount(hi), k = 0, bad = 0;
    if (n > 32) return -1;
    const uint8_t *nib = in + TB_PACKED_HEAD;
    memset(s->board, 0, 90);
    /* visit only the occupied squares, lowest first */
    for (; lo; lo &= lo - 1, k++) {
        uint8_t pc = (nib[k >> 1] >> ((k & 1) * 4)) & 15;
        bad |= !TYPE(pc);
        s->board[__builtin_ctzll(lo)] = pc;
    }
    for (; hi; hi &= hi - 1, k++) {
        uint8_t pc = (nib[k >> 1] >> ((k & 1) * 4)) & 15;
        bad |= !TYPE(pc);
        s->board[64 + __builtin_ctz(hi)] = pc;
    }
    if (bad) return -1;
    s->turn = in[11] >> 2 & 1;
    s->rule = in[12];
    return TB_PACKED_HEAD + (n + 1) / 2;
}

/* Bytes read, or a negative code: -1 malformed, -3 kings, -6 illegal check. */
int tb_unpack(Pos *p, const uint8_t *in, size_t avail) {
    Lite s;
    if (avail < TB_PACKED_HEAD) return -1;
    int size = TB_PACKED_HEAD + (packed_pieces(in) + 1) / 2;
    if ((size_t)size > avail || unpack_lite(in, &s) < 0) return -1;
    memset(p, 0, offsetof(Pos, st) + sizeof(State));
    int kings[2] = {0, 0};
    for (int sq = 0; sq < 90; sq++) {
        uint8_t pc = s.board[sq];
        p->board[sq] = pc;
        if (TYPE(pc) == KING) p->king[COLOR(pc)] = (uint8_t)sq, kings[COLOR(pc)]++;
    }
    if (kings[RED] != 1 || kings[BLACK] != 1) return -3;
    p->turn = s.turn;
    int code = finish_root(p, s.rule, 1);
    return code ? code : size;
}

/*
 * The legal moves of n boards, each 90 piece codes and a side to move: row i
 * of `moves` holds TB_MAX_MOVES entries, those left over are 65535. Returns 0,
 * or -(i + 1) when board i is not a position. Keeps no state between calls.
 *
 * With `allow_waiting_check` a board on which the side not to move stands in
 * check is accepted: a position with its turn changed. Its moves are generated
 * as on any other board: they include the capture of that side's king, unless
 * it would leave the capturer's own king attacked (a pinned checker).
 */
int64_t tb_legal_batch(const uint8_t *boards, const uint8_t *turn, uint64_t n, uint16_t *moves,
                       int allow_waiting_check) {
    Pos *p = calloc(1, sizeof(Pos));
    if (!p) return -(int64_t)(n + 1);
    int64_t failed = 0;
    for (uint64_t i = 0; i < n && !failed; i++, moves += TB_MAX_MOVES) {
        int kings[2] = {0, 0}, count = 0;
        memcpy(p->board, boards + i * 90, 90);
        for (int sq = 0; sq < 90; sq++) {
            uint8_t pc = p->board[sq];
            if (TYPE(pc) == KING) p->king[COLOR(pc)] = (uint8_t)sq, kings[COLOR(pc)]++;
        }
        p->turn = turn[i];
        int bad = turn[i] > 1 || kings[RED] != 1 || kings[BLACK] != 1;
        if (!bad) {
            int code = finish_root(p, 0, 1);
            bad = code && !(allow_waiting_check && code == WAITING_SIDE_IN_CHECK);
        }
        if (bad)
            failed = -(int64_t)(i + 1);
        else
            count = tb_legal_moves(p, moves);
        for (int k = count; k < TB_MAX_MOVES; k++) moves[k] = 65535;
    }
    free(p);
    return failed;
}

/*
 * Finds where each packed position starts in a blob of them laid end to
 * end. Writes count + 1 offsets and returns count; -1 when the blob does not
 * end on a boundary, -2 when it holds more than `max` positions.
 */
int64_t tb_packed_index(const uint8_t *blob, uint64_t nbytes, uint64_t *offsets, uint64_t max) {
    uint64_t at = 0, count = 0;
    while (at < nbytes) {
        if (count == max) return -2;
        if (nbytes - at < TB_PACKED_HEAD) return -1;
        offsets[count++] = at;
        at += (uint64_t)(TB_PACKED_HEAD + (packed_pieces(blob + at) + 1) / 2);
    }
    if (at != nbytes) return -1;
    offsets[count] = at;
    return (int64_t)count;
}

/* ---- bulk interface: decoding ----------------------------------------- */

/*
 * Each decoded position is written as 90 board bytes (the piece codes of
 * this file), with its side to move and plies since the last capture in
 * two parallel arrays. Both functions return 0, or -(i + 1) when sample i
 * cannot be decoded. Neither keeps state between calls, so they may run on
 * several threads at once.
 */

int64_t tb_decode_packed(const uint8_t *blob, const uint64_t *offsets, uint64_t count,
                         const uint64_t *index, uint64_t n,
                         uint8_t *boards, uint8_t *turn, uint8_t *rule) {
    Lite s;
    for (uint64_t i = 0; i < n; i++) {
        if (index[i] >= count || unpack_lite(blob + offsets[index[i]], &s) < 0)
            return -(int64_t)(i + 1);
        memcpy(boards + i * 90, s.board, 90);
        turn[i] = s.turn;
        rule[i] = s.rule;
    }
    return 0;
}

/*
 * Sample i is game[i] after ply[i] of its moves. Game g owns
 * moves[offsets[g] .. offsets[g + 1]), in the API encoding, and starts from
 * the packed position at starts + start[g], or from the opening array when
 * start[g] is negative. The moves are trusted to be legal: a lot is checked
 * when it is built. A sample that follows one of the same game at a lower
 * or equal ply continues from it instead of replaying from the start, so
 * sorted samples cost one move each.
 */
int64_t tb_decode_games(const uint16_t *moves, const uint64_t *offsets, uint64_t n_games,
                        const int32_t *start, const uint8_t *starts,
                        const uint32_t *game, const uint32_t *ply, uint64_t n,
                        uint8_t *boards, uint8_t *turn, uint8_t *rule) {
    Lite s;
    uint64_t current = UINT64_MAX;
    uint32_t done = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t g = game[i];
        uint32_t want = ply[i];
        if (g >= n_games || want > offsets[g + 1] - offsets[g]) return -(int64_t)(i + 1);
        if (g != current || want < done) {
            if (start[g] < 0) {
                memcpy(s.board, START_BOARD, 90);
                s.turn = RED, s.rule = 0;
            } else if (unpack_lite(starts + start[g], &s) < 0) {
                return -(int64_t)(i + 1);
            }
            current = g, done = 0;
        }
        const uint16_t *mv = moves + offsets[g];
        for (; done < want; done++) {
            unsigned m = mv[done];
            if (m >= 8100) return -(int64_t)(i + 1);
            unsigned from = m / 90, to = m % 90;
            s.rule = s.board[to] ? 0 : (uint8_t)(s.rule + (s.rule < 255));
            s.board[to] = s.board[from];
            s.board[from] = 0;
            s.turn ^= 1;
        }
        memcpy(boards + i * 90, s.board, 90);
        turn[i] = s.turn;
        rule[i] = s.rule;
    }
    return 0;
}
