-- DJINN 20 Questions for the TI-Nspire CX / CX II (Lua, API level 2.0).
--
-- The same engine as firmware/game.h: every object keeps a log-likelihood score,
-- each answer adds log P(answer | object) from the calibrated matrix, questions are
-- chosen by expected information gain, and the djinn guesses once its leader holds
-- GUESS_CONFIDENCE of the posterior. Skip and undo work as on the board.
--
-- nspire/build.py fills in the data below from firmware/matrix.h, precomputes the
-- opening book and packs the result into djinn.tns.
-- Keys: Y yes, N no, S (or ?) skip, U undo, Enter new game, Esc title screen.

platform.apilevel = "2.0"

--@DATA@--

local byte, log, exp, floor, min = string.byte, math.log, math.exp, math.floor, math.min
local N, Q = #OBJECTS, #QUESTIONS
local MAX_QUESTIONS = 40           -- moves (questions + wrong guesses) before the final guess
local GUESS_CONFIDENCE = 0.6       -- posterior share of the leader needed to guess
local SPAN = 13 * log(2)           -- objects this far behind the leader carry no weight
local MASS = 0.999                 -- questions are scored on the objects holding this much of the posterior

local function entropy(p)
    if p <= 0 or p >= 1 then return 0 end
    return -(p * log(p) + (1 - p) * log(1 - p)) / log(2)
end

-- Per cell character code: P(yes), log P(yes), log P(no), and the answer's entropy in bits.
-- Indexed 1..127 so lookups stay in the fast array part of the tables.
local P, LY, LN, HC = {}, {}, {}, {}
for c = 1, 127 do P[c], LY[c], LN[c], HC[c] = 0, 0, 0, 0 end
for i = 1, #ALPHABET do
    local c, p = byte(ALPHABET, i), LEVELS[i]
    P[c], LY[c], LN[c], HC[c] = p, log(p), log(1 - p), entropy(p)
end

-- An object's answers to every question as an array of character codes, decoded once.
local decoded = {}
local function column(o)
    local col = decoded[o]
    if not col then
        col = {byte(COLS[o], 1, Q)}
        decoded[o] = col
    end
    return col
end

scores, eliminated, asked, history, num_asked = {}, {}, {}, {}, 0

function reset_game()
    for o = 1, N do scores[o], eliminated[o] = 0, false end
    for q = 1, Q do asked[q] = false end
    history, num_asked = {}, 0
end

function top_object()
    local best, idx = -math.huge, 1
    for o = 1, N do
        if not eliminated[o] and scores[o] > best then best, idx = scores[o], o end
    end
    return idx
end

-- Objects that still carry posterior weight, their weights (the leader's is 1), and the total.
function collect_active()
    local best = scores[top_object()]
    local act, w, total = {}, {}, 0
    for o = 1, N do
        local gap = best - scores[o]
        if not eliminated[o] and gap < SPAN then
            local x = exp(-gap)
            act[#act + 1], w[#w + 1], total = o, x, total + x
        end
    end
    return act, w, total
end

-- The objects holding MASS of the posterior: drop the faintest half-nat bands below the leader
-- for as long as they add up to less than the rest.
local function focus(act, w, total)
    local nb = floor(SPAN * 2) + 1
    local bins, band = {}, {}
    for b = 1, nb do bins[b] = 0 end
    for i = 1, #act do
        local b = floor(-log(w[i]) * 2) + 1
        band[i], bins[b] = b, bins[b] + w[i]
    end
    local cut, dropped = nb + 1, 0
    while cut > 1 and dropped + bins[cut - 1] <= (1 - MASS) * total do
        cut = cut - 1
        dropped = dropped + bins[cut]
    end
    local fa, fw, ft = {}, {}, 0
    for i = 1, #act do
        if band[i] < cut then fa[#fa + 1], fw[#fw + 1], ft = act[i], w[i], ft + w[i] end
    end
    return fa, fw, ft
end

-- The answers so far as "yyn...", if they are only answers (no skips or guesses).
local function book_path()
    local path = {}
    for i, m in ipairs(history) do
        if m.kind ~= "answer" then return nil end
        path[i] = m.yes and "y" or "n"
    end
    return table.concat(path)
end

-- A question search that can run a slice at a time, so the screen keeps animating.
-- It finds the question whose answer is expected to tell us the most:
-- I(answer; object) = H(P(yes)) - sum_o P(o) H(P(yes | o)).
function new_search()
    local path = book_path()
    if path and BOOK[path] then return {done = true, best = BOOK[path]} end
    local act, w, total = collect_active()
    local fa, fw, ft = focus(act, w, total)
    return {objects = fa, w = fw, total = ft, cols = {}, i = 1, q = 1,
            best = 1, best_gain = -math.huge, done = false}
end

-- Do about `budget` cells of work; returns true when the search is finished.
function search_step(s, budget)
    local objects, cols, w = s.objects, s.cols, s.w
    local n = #objects
    while budget > 0 and s.i <= n do  -- first decode the columns of the objects in play
        cols[s.i] = column(objects[s.i])
        s.i, budget = s.i + 1, budget - Q
    end
    while budget > 0 and s.q <= Q do
        local q = s.q
        if not asked[q] then
            local yes, cond = 0, 0
            for i = 1, n do
                local c, wi = cols[i][q], w[i]
                yes = yes + wi * P[c]
                cond = cond + wi * HC[c]
            end
            local gain = entropy(yes / s.total) - cond / s.total
            if gain > s.best_gain then s.best, s.best_gain = q, gain end
        end
        s.q, budget = q + 1, budget - n
    end
    s.done = s.q > Q
    return s.done
end

function pick_question()
    local s = new_search()
    while not s.done do search_step(s, math.huge) end
    return s.best
end

local function score_answer(q, yes, sign)
    local t = yes and LY or LN
    for o = 1, N do
        local col = decoded[o]
        local c = col and col[q] or byte(COLS[o], q)
        scores[o] = scores[o] + sign * t[c]
    end
end

function apply_answer(q, yes)
    score_answer(q, yes, 1)
    asked[q], num_asked = true, num_asked + 1
    history[#history + 1] = {kind = "answer", id = q, yes = yes}
end

function skip_question(q)
    asked[q] = true
    history[#history + 1] = {kind = "skip", id = q}
end

function reject_guess(o)
    eliminated[o], num_asked = true, num_asked + 1
    history[#history + 1] = {kind = "guess", id = o}
end

-- Take back the last answer, skip or "no" to a guess. Returns false if there is nothing to undo.
function undo_move()
    local m = table.remove(history)
    if not m then return false end
    if m.kind == "answer" then
        score_answer(m.id, m.yes, -1)
        asked[m.id], num_asked = false, num_asked - 1
    elseif m.kind == "skip" then
        asked[m.id] = false
    else
        eliminated[m.id], num_asked = false, num_asked - 1
    end
    return true
end

-- Guess when out of moves or questions, or when the leader's share of the posterior is high enough.
function should_guess(total)
    if num_asked >= MAX_QUESTIONS then return true end
    local open = false
    for q = 1, Q do
        if not asked[q] then open = true break end
    end
    if not open then return true end
    if not total then
        local _
        _, _, total = collect_active()
    end
    return 1 / total >= GUESS_CONFIDENCE
end

reset_game()

if not platform.window then return end  -- loaded by a desktop test, not on the calculator

------------------------------------------------------------------------------- the djinn

local ms = timer.getMilliSecCounter
local sin, cos, pi, abs, max, sqrt = math.sin, math.cos, math.pi, math.abs, math.max, math.sqrt
local start_ms = ms()

local state = "title"      -- title, thinking, question, guess, won, lost
local current_q, current_guess, conf = nil, nil, 0
local note, note_color             -- a line above the next question
local search, think_started, think_done
local state_since = 0
local neff, trail = N, {}          -- how many equally likely things the posterior is worth, after each move
local counter = {from = N, to = N, t0 = -10}
local mood, popup                  -- a passing reaction, and the "÷4" that floats off the pile
local said_close = false

local function now() return (ms() - start_ms) / 1000 end

local function set_state(s)
    state, state_since = s, now()
end

-- the posterior, for the screen ----------------------------------------------------------

-- Its total weight (the leader's is 1) and its perplexity: how many equally likely things it is worth.
local function spread()
    local best = scores[top_object()]
    local total, s = 0, 0
    for o = 1, N do
        local gap = best - scores[o]
        if not eliminated[o] and gap < SPAN then
            local x = exp(-gap)
            total, s = total + x, s + x * gap
        end
    end
    return total, exp(log(total) + s / total)
end

-- How likely the djinn thinks a yes to question q is.
local function predict(q)
    local best = scores[top_object()]
    local total, yes = 0, 0
    for o = 1, N do
        local gap = best - scores[o]
        if not eliminated[o] and gap < SPAN then
            local x, col = exp(-gap), decoded[o]
            total, yes = total + x, yes + x * P[col and col[q] or byte(COLS[o], q)]
        end
    end
    return yes / total
end

-- 0 while every object is equally likely, 1 once only one is left.
local function closeness(n) return 1 - log(max(n, 1)) / log(N) end

-- drawing helpers -------------------------------------------------------------------------

local function color(gc, c) gc:setColorRGB(c[1], c[2], c[3]) end

local function disc(gc, x, y, r) gc:fillArc(x - r, y - r, 2 * r, 2 * r, 0, 360) end

local function oval(gc, x, y, rx, ry) gc:fillArc(x - rx, y - ry, 2 * rx, 2 * ry, 0, 360) end

local function rounded(gc, x, y, w, h, r)
    gc:fillRect(x + r, y, w - 2 * r, h)
    gc:fillRect(x, y + r, w, h - 2 * r)
    disc(gc, x + r, y + r, r)
    disc(gc, x + w - r - 1, y + r, r)
    disc(gc, x + r, y + h - r - 1, r)
    disc(gc, x + w - r - 1, y + h - r - 1, r)
end

local function sparkle(gc, x, y, size)
    gc:fillPolygon({x, y - size, x + size * 0.28, y - size * 0.28, x + size, y, x + size * 0.28, y + size * 0.28,
                    x, y + size, x - size * 0.28, y + size * 0.28, x - size, y, x - size * 0.28, y - size * 0.28})
end

-- A pill from its centre, length, radius and tilt (radians clockwise from upright).
local function pill(gc, x, y, len, r, a)
    local l = max(0, len / 2 - r)
    local dx, dy, px, py = sin(a) * l, -cos(a) * l, cos(a) * r, sin(a) * r
    disc(gc, x + dx, y + dy, r)
    disc(gc, x - dx, y - dy, r)
    if l > 0 then
        gc:fillPolygon({x + dx + px, y + dy + py, x - dx + px, y - dy + py,
                        x - dx - px, y - dy - py, x + dx - px, y + dy - py})
    end
end

local function lerp(a, b, s) return a + (b - a) * s end

local function mix(a, b, s) return {lerp(a[1], b[1], s), lerp(a[2], b[2], s), lerp(a[3], b[3], s)} end

local BG, SHADOW, TRACK, FLOOR = {243, 244, 246}, {224, 227, 233}, {225, 228, 234}, {232, 234, 238}
local INK, SUB, WHITE = {28, 30, 38}, {130, 136, 150}, {255, 255, 255}
local BLUE, PURPLE, PINK, ORANGE = {17, 133, 254}, {149, 92, 255}, {255, 51, 153}, {255, 102, 0}
local AMBER, TEAL, BROWN, GRAY, BLACK = {255, 153, 0}, {0, 187, 167}, {151, 107, 65}, {119, 119, 119}, {0, 0, 0}
local KIN = {ORANGE, AMBER, TEAL, PURPLE, BLUE, PINK, BROWN, GRAY, BLACK}
local HEAT = {BLUE, PURPLE, PINK, ORANGE}  -- the djinn's colour, from cold to hot

local function heat(c)
    c = min(1, max(0, c)) * (#HEAT - 1)
    local i = min(#HEAT - 2, floor(c))
    return mix(HEAT[i + 1], HEAT[i + 2], c - i)
end

-- The "~N things left" counter rolls from one value to the next.
local function counted()
    local s = min(1, (now() - counter.t0) / 0.8)
    return counter.from * (counter.to / counter.from) ^ (1 - (1 - s) ^ 3)
end

local function count_to(n) counter = {from = counted(), to = n, t0 = now()} end

-- the pile ----------------------------------------------------------------------------------

-- One little blob for every half bit of uncertainty left: 22 to start, and an answer that halves
-- the possibilities knocks two off the top. Surprises put some back.
local SHAPES = {
    function() return 1 end,                                               -- round
    function(a) return 0.95 / (cos(a) ^ 4 + sin(a) ^ 4) ^ 0.25 end,        -- squarish
    function(a) return 1 + 0.2 * cos(3 * a) end,                           -- triangle
    function(a) return 1 + 0.1 * cos(5 * a) end,                           -- cloud
    function(a) return 1 / sqrt((cos(a) / 1.2) ^ 2 + (sin(a) / 0.82) ^ 2) end,  -- egg
}
local SLOTS = {}
do
    math.randomseed(11)
    for row, count in ipairs({8, 7, 5, 2}) do
        for j = 1, count do
            local s, rot, f = 4.6 + math.random() * 1.5, math.random() * 2 * pi, SHAPES[math.random(#SHAPES)]
            local poly = {}
            for k = 0, 11 do
                local a = k * pi / 6
                local r = s * f(a - rot)
                poly[2 * k + 1], poly[2 * k + 2] = cos(a) * r, sin(a) * r
            end
            SLOTS[#SLOTS + 1] = {x = (8 - count) * 5.5 + (j - 1) * 11 + math.random(-8, 8) / 10,
                                 y = -(row - 1) * 9 + math.random(-8, 8) / 10, s = s, poly = poly,
                                 color = KIN[(#SLOTS * 4 + math.random(0, 1)) % #KIN + 1],
                                 look = math.random(-10, 10) / 10, blink = math.random() * 5}
        end
    end
end

local pile = {n = 0, born = {}, gone = {}, changed = -10}

local function pile_size(n)
    return min(#SLOTS, max(1, floor(log(max(n, 1)) / log(2) * 2 + 0.5)))
end

-- Blobs leave from the top of the pile and land back on it, one after another.
local function set_pile(n, gap)
    local t = now()
    gap = gap or 0.05
    if n < pile.n then
        for i = pile.n, n + 1, -1 do pile.gone[i], pile.born[i] = t + (pile.n - i) * gap, nil end
    elseif n > pile.n then
        for i = pile.n + 1, n do pile.born[i], pile.gone[i] = t + (i - pile.n - 1) * gap, nil end
    end
    if n ~= pile.n then pile.changed = t end
    pile.n = n
end

local function mini(gc, x, y, sl, k, t)
    local p, pts = sl.poly, {}
    for i = 1, 24, 2 do pts[i], pts[i + 1] = x + p[i] * k, y + p[i + 1] * k end
    color(gc, sl.color)
    gc:fillPolygon(pts)
    if k > 0.7 and (t + sl.blink) % 4.7 > 0.15 then
        gc:setColorRGB(255, 255, 255)
        local ew, ex, ey = sl.s > 5.3 and 2 or 1, floor(x + sl.look * 1.3), floor(y - sl.s * 0.3)
        gc:fillRect(ex - 1 - ew, ey - 1, ew, ew + 1)
        gc:fillRect(ex + 1, ey - 1, ew, ew + 1)
    end
end

local function draw_pile(gc, px, py, t, hop)
    color(gc, FLOOR)
    oval(gc, px + 40, py + 7, 50, 3)
    for i, sl in ipairs(SLOTS) do
        local x, y = px + sl.x, py + sl.y
        local born, gone = pile.born[i], pile.gone[i]
        if gone then
            local e = t - gone
            if e < 0 then
                mini(gc, x, y, sl, 1, t)
            elseif e < 0.35 then                        -- hops up and pops into a puff
                local s = e / 0.35
                mini(gc, x, y - 9 * s, sl, 1 - s, t)
                for p = 0, 4 do
                    local a = p * 2 * pi / 5 + i
                    disc(gc, x + cos(a) * (4 + 11 * s), y - 9 * s + sin(a) * (4 + 11 * s), 1.8 * (1 - s))
                end
            end
        elseif i <= pile.n and not (born and t < born) then
            local dy = hop and -abs(sin(t * 7 + i * 0.7)) * 4 or 0
            if born and t - born < 0.4 then             -- drops in with a little bounce
                local s = (t - born) / 0.4
                dy = s < 0.7 and -46 * (1 - s / 0.7) ^ 2 or -3 * sin((s - 0.7) / 0.3 * pi)
            end
            mini(gc, x, y + dy, sl, 1, t)
        end
    end
end

-- the djinn ---------------------------------------------------------------------------------

-- The djinn is a shapeshifter. Each form is its outline's radius at SAMPLES angles, and it melts
-- from one form into the next: a soft square while it asks, a cloud while it thinks, a peak when
-- something surprises it, a diamond when it guesses, round when it wins, a puddle when it loses.
local R, SAMPLES = 22, 40

local function outline(f)
    local r = {}
    for k = 1, SAMPLES do r[k] = f((k - 1) * 2 * pi / SAMPLES) end
    return r
end

local function squircle(p, rot, size)
    return function(a)
        local c, s = abs(cos(a - rot)), abs(sin(a - rot))
        return size / (c ^ p + s ^ p) ^ (1 / p)
    end
end

local FORMS = {
    blob = outline(squircle(3, -0.15, 0.93)),
    cloud = outline(function(a) return 0.97 + 0.09 * cos(5 * a + pi / 2) end),
    round = outline(function() return 1 end),
    peak = outline(function(a) return 1 + 0.15 * cos(3 * (a + pi / 2)) end),
    diamond = outline(squircle(2.6, pi / 4 - 0.1, 0.95)),
    puddle = outline(function(a) return 1 / sqrt((cos(a) / 1.3) ^ 2 + (sin(a) / 0.7) ^ 2) end),
}
local form, form_t = outline(function() return 1 end), nil

local function morph(target, t)
    local s = form_t and min(1, (t - form_t) * 8) or 1
    local goal = FORMS[target]
    for k = 1, SAMPLES do form[k] = lerp(form[k], goal[k], s) end
    form_t = t
end

-- o.form: its shape; o.eyes: open, round, happy, sad; o.lx and o.ly: where it looks, -1..1;
-- o.sx and o.sy: squash and stretch.
local function djinn(gc, x, y, t, o)
    local sx, sy, col = o.sx or 1, o.sy or 1, o.color
    morph(o.form or "blob", t)
    local pts = {}
    for k = 1, SAMPLES do
        local a = (k - 1) * 2 * pi / SAMPLES
        local r = R * form[k] * (1 + 0.03 * sin(3 * a + t * 2.3) + 0.02 * sin(2 * a - t * 1.7))
        pts[2 * k - 1], pts[2 * k] = x + cos(a) * r * sx, y + sin(a) * r * sy
    end
    color(gc, col)
    gc:fillPolygon(pts)
    local lx, ly, kind = o.lx or 0, o.ly or 0, o.eyes or "open"
    local blink = (t % 3.6) < 0.12
    for side = -1, 1, 2 do
        local ex, ey = x + (side * 8 + lx * 6) * sx, y + (-3 + ly * 5) * sy
        gc:setColorRGB(255, 255, 255)
        if kind == "round" then
            disc(gc, ex, ey, 5)
        elseif kind == "happy" then
            gc:fillArc(ex - 5, ey - 3, 10, 10, 0, 180)
            color(gc, col)
            gc:fillArc(ex - 2.5, ey - 0.5, 5, 6, 0, 180)
        elseif kind == "sad" then
            pill(gc, ex, ey + 2, 9, 2.7, -side * 0.45)
        elseif blink then
            oval(gc, ex, ey + 2, 3.6, 1.4)
        else
            pill(gc, ex, ey, 12, 3.2, lx * 0.35)
        end
    end
end

-- "!" over its head, popping in at size k.
local function bang(gc, x, y, k, a)
    color(gc, PINK)
    pill(gc, x, y - 5 * k, 11 * k, 2.4 * k, a)
    disc(gc, x - sin(a) * 6 * k, y + 5 * k, 2.4 * k)
end

-- How a passing reaction moves the djinn; returns its offset.
local function react_pose(o, m, e)
    if not m then return 0, 0 end
    local k = m.kind
    if k == "surprised" or k == "shocked" then
        local s = sin(min(1, e / 0.45) * pi)
        o.form, o.eyes, o.sx, o.sy, o.lx, o.ly = "peak", "round", 1 - 0.08 * s, 1 + 0.16 * s, 0, -0.2
        return k == "shocked" and sin(e * 45) * 2.5 * max(0, 1 - e / 0.9) or 0, -12 * s
    elseif k == "wow" then
        o.form, o.eyes = "round", "happy"
        return 0, -abs(sin(e * 8)) * 7 * max(0, 1 - e / 1.1)
    elseif k == "knew" then
        o.form, o.eyes = "round", "happy"
        return 0, sin(min(1, e / 0.5) * pi) * 3
    elseif k == "shrug" then
        o.lx, o.ly = -0.8, -0.4
    end
    return 0, 0
end

local function react_marks(gc, m, e, x, y)
    if not m then return end
    local pop = min(1, e / 0.15) * (1 + 0.35 * sin(min(1, e / 0.35) * pi))
    if m.kind == "surprised" then
        bang(gc, x + 22, y - 28, pop, 0.2)
    elseif m.kind == "shocked" then
        bang(gc, x + 16, y - 31, pop * 0.9, -0.1)
        bang(gc, x + 28, y - 27, pop * 0.9, 0.35)
    elseif m.kind == "wow" then
        color(gc, AMBER)
        for i = 1, 6 do
            local a, r = i * pi / 3 + e * 2, 24 + e * 26
            sparkle(gc, x + cos(a) * r, y + sin(a) * r * 0.8, 3.5 * max(0, 1 - e / 1.1))
        end
    end
end

-- Sparkles circling the djinn once it is getting warm.
local function warm_sparkles(gc, x, y, t, c)
    if c < 0.7 then return end
    local k = (c - 0.7) / 0.3
    for i = 1, 3 do
        local a, tw = t * 1.3 + i * 2.1, (sin(t * 5 + i * 2) + 1) / 2
        color(gc, mix(BG, AMBER, k * (0.4 + 0.6 * tw)))
        sparkle(gc, x + cos(a) * 31, y + sin(a) * 25, 1.5 + 2.5 * tw * k)
    end
end

-- text and furniture ----------------------------------------------------------------------

-- Text wrapped to a width; returns the lines.
local function wrap(gc, text, width)
    local lines, line = {}, ""
    for word in text:gmatch("%S+") do
        local try = line == "" and word or line .. " " .. word
        if gc:getStringWidth(try) > width and line ~= "" then
            lines[#lines + 1], line = line, word
        else
            line = try
        end
    end
    if line ~= "" then lines[#lines + 1] = line end
    return lines
end

local function centered(gc, text, cx, y)
    gc:drawString(text, cx - gc:getStringWidth(text) / 2, y, "top")
end

-- A speech bubble with its tail pointing at (tx, ty).
local function bubble(gc, x, y, w, h, tx, ty)
    color(gc, SHADOW)
    rounded(gc, x, y + 2, w, h, 12)
    color(gc, WHITE)
    gc:fillPolygon({x + 4, y + h * 0.5 - 7, x + 4, y + h * 0.5 + 7, tx, ty})
    rounded(gc, x, y, w, h, 12)
end

-- A small bubble of bouncing dots while it thinks.
local function typing(gc, x, y, t)
    color(gc, SHADOW)
    rounded(gc, x, y + 2, 46, 24, 12)
    color(gc, WHITE)
    rounded(gc, x, y, 46, 24, 12)
    disc(gc, x - 6, y + 27, 3.5)
    disc(gc, x - 14, y + 33, 2)
    color(gc, SUB)
    for i = 0, 2 do disc(gc, x + 13 + i * 10, y + 12 - max(0, sin(t * 7 - i * 0.9)) * 3, 2.6) end
end

-- Key caps along the bottom, e.g. {{"Y", "yes", TEAL}, {"N", "no", PINK}}.
local function keys(gc, list, w, y)
    local total = 0
    for _, k in ipairs(list) do
        gc:setFont("sansserif", "b", 9)
        local cap = math.max(14, gc:getStringWidth(k[1]) + 8)
        gc:setFont("sansserif", "r", 9)
        total = total + cap + 4 + gc:getStringWidth(k[2]) + 12
    end
    local x = (w - total + 12) / 2
    for _, k in ipairs(list) do
        gc:setFont("sansserif", "b", 9)
        local cap = math.max(14, gc:getStringWidth(k[1]) + 8)
        color(gc, k[3])
        rounded(gc, x, y, cap, 14, 4)
        color(gc, WHITE)
        centered(gc, k[1], x + cap / 2, y)
        gc:setFont("sansserif", "r", 9)
        color(gc, SUB)
        gc:drawString(k[2], x + cap + 4, y, "top")
        x = x + cap + 4 + gc:getStringWidth(k[2]) + 12
    end
end

local function format_factor(f)
    if f >= 9.5 then return ("%d"):format(floor(f + 0.5)) end
    return (("%.1f"):format(f):gsub("%.0$", ""))
end

local function commas(n)
    local s = tostring(n)
    while true do
        local k
        s, k = s:gsub("^(%d+)(%d%d%d)", "%1,%2")
        if k == 0 then return s end
    end
end

-- The "÷4" from the last answer, floating up and fading.
local function draw_popup(gc, px, py, t)
    if not popup then return end
    local top = SLOTS[max(1, pile.n)]
    local x, y = px + top.x + 36, py + top.y - 16
    local e = t - popup.t0
    if e > 1.4 then popup = nil return end
    color(gc, mix(popup.color, BG, max(0, (e - 0.8) / 0.6)))
    gc:setFont("sansserif", "b", popup.big and 16 or 12)
    centered(gc, popup.text, x, y - (1 - (1 - min(1, e / 0.5)) ^ 2) * 14)
end

-- How the possibilities narrowed, one bar per move on a log scale, coloured from cold to hot.
-- Pink dots mark the answers that surprised it.
local function chart(gc, x, y, w, h, solved, e)
    local n = #history
    local bars = n + 1 + (solved and 1 or 0)
    local bw = min(10, floor((w - bars + 1) / bars))
    local x0 = floor(x + (w - bars * (bw + 1) + 1) / 2)
    local top, last = log(N), N
    for i = 0, bars - 1 do
        local v = i > n and 1 or trail[i] or last
        if e > i * 0.04 then
            local frac = log(max(v, 1)) / top
            local bh = floor(2 + (h - 2) * frac)
            local bx = x0 + i * (bw + 1)
            color(gc, heat(1 - frac))
            gc:fillRect(bx, y + h - bh, bw, bh)
            if i > 0 and v > last * 1.25 then
                color(gc, PINK)
                disc(gc, bx + bw / 2, y + h - bh - 4, 1.6)
            end
        end
        last = v
    end
end

local function confetti(gc, w, h, t, e)
    for i = 1, 18 do
        local x = (i * 57) % w + sin(t * 2 + i) * 8
        local y = (e * (46 + (i % 4) * 14) - (i * 37) % 110 - 10) % (h + 20) - 10
        if e * (46 + (i % 4) * 14) - (i * 37) % 110 > 0 and y > 20 then
            color(gc, KIN[i % #KIN + 1])
            if i % 2 == 0 then
                disc(gc, x, y, 2.2)
            else
                local a = t * 4 + i
                local c, s = cos(a) * 2.6, sin(a) * 2.6
                gc:fillPolygon({x + c, y + s, x - s, y + c, x - c, y - s, x + s, y - c})
            end
        end
    end
end

local function status_bar(gc, w, n)
    local label, sub
    if state == "guess" then
        label = "My guess"
    elseif state == "won" then
        label = "Solved!"
    elseif state == "lost" then
        label = "Stumped"
    else
        label, sub = ("Question %d"):format(num_asked + 1), "of " .. MAX_QUESTIONS
    end
    gc:setFont("sansserif", "b", 9)
    color(gc, INK)
    gc:drawString(label, 8, 4, "top")
    if sub then
        local x = 8 + gc:getStringWidth(label) + 4
        gc:setFont("sansserif", "r", 9)
        color(gc, SUB)
        gc:drawString(sub, x, 4, "top")
    end
    -- how close it is: what's left, and a meter from cold to hot with a little blob riding it
    local c = closeness(n)
    local mx, mw = w - 60, 50
    color(gc, TRACK)
    rounded(gc, mx, 8, mw, 7, 3)
    local fx = mx + 4 + (mw - 8) * c
    color(gc, heat(c))
    rounded(gc, mx, 8, fx - mx + 3, 7, 3)
    disc(gc, fx, 11, 6)
    gc:setColorRGB(255, 255, 255)
    gc:fillRect(fx - 3, 8, 1, 3)
    gc:fillRect(fx + 2, 8, 1, 3)
    local k = floor(n + 0.5)
    local text = ("~%d thing%s left"):format(k, k == 1 and "" or "s")
    gc:setFont("sansserif", "b", 9)
    color(gc, INK)
    gc:drawString(text, mx - 14 - gc:getStringWidth(text), 4, "top")
end

-- game flow ------------------------------------------------------------------------------

local function think()
    set_state("thinking")
    think_started, think_done = ms(), nil
    local total
    total, neff = spread()
    conf, trail[#history] = 1 / total, neff
    count_to(neff)
    set_pile(pile_size(neff))
    search = (not should_guess(total)) and new_search() or nil
end

local function react(kind, seconds)
    mood = {kind = kind, t0 = now(), till = now() + seconds}
end

-- Float up how much the last move cut the possibilities by (or grew them, in pink).
local function show_change(before)
    local f = before / neff
    if f >= 1.05 then
        popup = {text = "÷" .. format_factor(f), color = TEAL, t0 = now(), big = f >= 4}
    elseif f <= 1 / 1.05 then
        popup = {text = "×" .. format_factor(1 / f), color = PINK, t0 = now(), big = f <= 1 / 4}
    else
        popup = nil
    end
    return f
end

local function title()
    set_state("title")
    pile = {n = 0, born = {}, gone = {}, changed = now()}
    set_pile(#SLOTS, 0.06)
    count_to(N)
end

local function new_game()
    reset_game()
    note, mood, popup, said_close, trail = nil, nil, nil, false, {}
    think()
end

local function answer(yes)
    local p = predict(current_q)
    local expected, before = yes and p or 1 - p, neff
    apply_answer(current_q, yes)
    think()
    local f = show_change(before)
    if f < 1 / 1.25 then                    -- it knocked out the favourites
        react("shocked", 1.5)
        note, note_color = "Wait, really?!", PINK
    elseif expected < 0.2 then
        react("surprised", 1.2)
        note, note_color = "Oh! Didn't expect that.", PINK
    elseif f >= 4 then
        react("wow", 1.1)
        note, note_color = "Ooh, that narrows it down!", TEAL
    elseif expected > 0.93 then
        react("knew", 0.9)
    end
    if not note and neff < 6 and not said_close then
        note, note_color, said_close = "I'm getting close...", ORANGE, true
    end
end

local function undo()
    if undo_move() then note = "Undone." else note = "Nothing to undo." end
    note_color = SUB
    think()
end

function on.timer()
    if state == "thinking" then
        if search and not search.done then
            local t0 = ms()
            repeat search_step(search, 12000) until search.done or ms() - t0 > 70
        end
        if (not search or search.done) and not think_done then think_done = ms() end
        if think_done and ms() - think_started >= 350 then  -- linger a beat so it visibly thinks
            if search then
                current_q = search.best
                set_state("question")
            else
                current_guess = top_object()
                set_state("guess")
            end
        end
    end
    platform.window:invalidate()
end

function on.charIn(ch)
    ch = ch:lower()
    if state == "question" then
        note = nil
        if ch == "y" or ch == "n" then
            answer(ch == "y")
        elseif ch == "s" or ch == "?" then
            skip_question(current_q)
            think()
            note, note_color = "Skipped that one.", SUB
            react("shrug", 1)
        elseif ch == "u" then
            undo()
        end
    elseif state == "guess" then
        if ch == "y" then
            set_state("won")
        elseif ch == "n" then
            local before = neff
            reject_guess(current_guess)
            if num_asked > MAX_QUESTIONS then
                set_state("lost")
            else
                think()
                show_change(before)
                note, note_color = "Hmm! Let me keep asking...", PINK
                react("shocked", 1.4)
            end
        elseif ch == "u" then
            undo()
        end
    elseif state ~= "thinking" then
        new_game()
    end
    platform.window:invalidate()
end

function on.enterKey()
    if state == "title" or state == "won" or state == "lost" then new_game() end
end

function on.escapeKey()
    if state ~= "thinking" then
        title()
        platform.window:invalidate()
    end
end

-- painting -------------------------------------------------------------------------------

function on.paint(gc)
    local w, h = platform.window:width(), platform.window:height()
    local t = now()
    color(gc, BG)
    gc:fillRect(0, 0, w, h)
    gc:setPen("thin", "smooth")

    local n = counted()
    local c = closeness(n)
    local px, py = 18, h - 33                          -- the pile's bottom-left
    local x, y = 60, 90 + sin(t * 2.2) * 2.5           -- the djinn
    local o = {color = heat(c), lx = 0.6, ly = -0.15}
    local m = mood and t < mood.till and mood or nil
    local me = m and t - m.t0 or 0
    local bx, by, bw = 122, 26, w - 130
    local footer = h - 19

    if state == "title" then
        local e = t - state_since
        local k = min(1, e / 0.6)
        local s = 1 - (1 - k) ^ 3 + sin(k * pi) * 0.25
        draw_pile(gc, px, py, t)
        o.sx, o.sy = s, s
        if e < 1.8 then o.lx, o.ly = -0.1, 0.8 end    -- watches the pile fill up
        djinn(gc, x, y, t, o)
        gc:setFont("sansserif", "b", 24)
        local word, cols = "DJINN", {BLUE, PURPLE, PINK, ORANGE, TEAL}
        local lx = 214 - gc:getStringWidth(word) / 2
        for i = 1, #word do
            local ch = word:sub(i, i)
            color(gc, cols[i])
            gc:drawString(ch, lx, 38 + sin(t * 3 - i * 0.7) * 2, "top")
            lx = lx + gc:getStringWidth(ch)
        end
        color(gc, INK)
        gc:setFont("sansserif", "r", 11)
        centered(gc, "Think of any thing at all.", 214, 82)
        centered(gc, "I'll read your mind.", 214, 99)
        color(gc, SUB)
        gc:setFont("sansserif", "r", 9)
        centered(gc, ("I know %s things."):format(commas(N)), 214, 122)
        if (t % 1.4) < 1 then
            gc:setFont("sansserif", "b", 10)
            color(gc, BLUE)
            centered(gc, "press enter", 214, 150)
        end
        return
    end

    if state == "won" then confetti(gc, w, h, t, t - state_since) end
    status_bar(gc, w, n)
    draw_pile(gc, px, py, t, state == "won")
    draw_popup(gc, px, py, t)

    if state == "thinking" then
        o.form, o.lx, o.ly = "cloud", 0.45 + sin(t * 2.6) * 0.3, -0.8
        local dx, dy = react_pose(o, m, me)
        djinn(gc, x + dx, y + dy, t, o)
        react_marks(gc, m, me, x + dx, y + dy)
        typing(gc, bx + 6, by + 6, t)
    elseif state == "question" then
        if (t % 5) < 1.3 then o.lx, o.ly = 0, 0.15 end  -- glances back at you now and then
        local dx, dy = react_pose(o, m, me)
        warm_sparkles(gc, x, y, t, c)
        djinn(gc, x + dx, y + dy, t, o)
        react_marks(gc, m, me, x + dx, y + dy)
        gc:setFont("sansserif", "b", 16)
        local lines, lh, size = wrap(gc, QUESTIONS[current_q], bw - 24), 21, 16
        if #lines > 4 or (note and #lines > 3) then
            gc:setFont("sansserif", "b", 12)
            lines, lh, size = wrap(gc, QUESTIONS[current_q], bw - 24), 16, 12
        end
        local fit = math.max(64, 24 + #lines * lh + (note and 16 or 0))   -- the bubble hugs the text
        bubble(gc, bx, by, bw, fit, x + 24, y - 4)
        local text_y = by + 12
        if note then
            gc:setFont("sansserif", "i", 9)
            color(gc, note_color)
            gc:drawString(note, bx + 12, text_y, "top")
            text_y = text_y + 16
        end
        color(gc, INK)
        gc:setFont("sansserif", "b", size)
        for i, line in ipairs(lines) do gc:drawString(line, bx + 12, text_y + (i - 1) * lh, "top") end
        keys(gc, {{"Y", "yes", TEAL}, {"N", "no", PINK}, {"S", "skip", AMBER}, {"U", "undo", PURPLE}}, w, footer)
    elseif state == "guess" then
        o.form, o.lx, o.ly = "diamond", 0.7, -0.1
        warm_sparkles(gc, x, y, t, 1)
        djinn(gc, x + 3, y, t, o)
        local bh = 112
        bubble(gc, bx, by, bw, bh, x + 26, y - 2)
        gc:setFont("sansserif", "r", 11)
        color(gc, SUB)
        centered(gc, "I think it's...", bx + bw / 2, by + 14)
        color(gc, INK)
        gc:setFont("sansserif", "b", 24)
        local name = OBJECTS[current_guess]
        local lh = 28
        if gc:getStringWidth(name) > bw - 20 then gc:setFont("sansserif", "b", 16) lh = 20 end
        local lines = wrap(gc, name, bw - 20)
        for i, line in ipairs(lines) do centered(gc, line, bx + bw / 2, by + 36 + (i - 1) * lh) end
        gc:setFont("sansserif", "b", 10)
        color(gc, heat(c))
        centered(gc, ("%d%% sure"):format(floor(conf * 100 + 0.5)), bx + bw / 2, by + 42 + #lines * lh)
        keys(gc, {{"Y", "yes!", TEAL}, {"N", "no", PINK}, {"U", "undo", PURPLE}}, w, footer)
    elseif state == "won" then
        local e = t - state_since
        local jump = abs(sin(t * 6)) * 9
        o.form, o.eyes, o.sy, o.sx = "round", "happy", 1 + 0.06 * sin(t * 12), 1 - 0.04 * sin(t * 12)
        djinn(gc, x, y - jump, t, o)
        local bh = 156
        bubble(gc, bx, by - 2, bw, bh, x + 24, y - jump - 4)
        color(gc, INK)
        gc:setFont("sansserif", "b", 16)
        centered(gc, "I knew it!", bx + bw / 2, by + 8)
        gc:setFont("sansserif", "b", 12)
        local lines = wrap(gc, OBJECTS[current_guess], bw - 24)
        for i, line in ipairs(lines) do centered(gc, line, bx + bw / 2, by + 30 + (i - 1) * 15) end
        gc:setFont("sansserif", "r", 9)
        color(gc, SUB)
        local q = num_asked
        centered(gc, ("in %d question%s"):format(q, q == 1 and "" or "s"), bx + bw / 2, by + 32 + #lines * 15)
        chart(gc, bx + 14, by + 72, bw - 28, 52, true, e)
        gc:setFont("sansserif", "r", 7)
        color(gc, SUB)
        centered(gc, "how fast I narrowed it down", bx + bw / 2, by + 130)
        keys(gc, {{"enter", "play again", BLUE}}, w, footer)
    elseif state == "lost" then
        local e = t - state_since
        o.form, o.eyes, o.color, o.lx, o.ly = "puddle", "sad", mix(heat(c), GRAY, 0.75), 0, 0.4
        djinn(gc, x, y + 12, t, o)
        bubble(gc, bx, by, bw, 140, x + 24, y + 2)
        color(gc, INK)
        gc:setFont("sansserif", "b", 16)
        centered(gc, "You stumped me!", bx + bw / 2, by + 12)
        gc:setFont("sansserif", "r", 11)
        color(gc, SUB)
        centered(gc, "Well played.", bx + bw / 2, by + 36)
        chart(gc, bx + 14, by + 62, bw - 28, 52, false, e)
        gc:setFont("sansserif", "r", 7)
        color(gc, SUB)
        centered(gc, "how close I got", bx + bw / 2, by + 120)
        keys(gc, {{"enter", "play again", BLUE}}, w, footer)
    end
end

-- For desktop previews of the screens.
function ui_state() return state, current_q, current_guess end
function ui_debug() return neff, pile.n, mood and mood.kind, popup and popup.text, note end

title()
timer.start(0.06)
