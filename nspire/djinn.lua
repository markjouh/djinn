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
local sin, cos, pi, abs = math.sin, math.cos, math.pi, math.abs
local start_ms = ms()

local state = "title"      -- title, thinking, question, guess, won, lost
local current_q, current_guess, note, conf, think_ms = nil, nil, nil, 0, nil
local search, think_started, think_done
local mood, mood_until = nil, 0  -- a passing reaction: "surprised" or "shrug"
local state_since = 0

local stars = {}
math.randomseed(17)
for i = 1, 30 do
    stars[i] = {x = math.random(0, 318), y = math.random(0, 150), phase = math.random() * 6.28,
                speed = 1 + math.random() * 2, big = math.random() < 0.2}
end

local function now() return (ms() - start_ms) / 1000 end

local function set_state(s)
    state, state_since = s, now()
end

-- drawing helpers ---------------------------------------------------------------------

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

local function lerp(a, b, s) return a + (b - a) * s end

local SKY_TOP, SKY_BOTTOM = {16, 14, 44}, {64, 36, 98}
local GOLD, GOLD_DARK, GOLD_LIGHT = {242, 198, 86}, {190, 138, 44}, {255, 236, 160}
local BODY, BODY_SHADE, FACE = {70, 182, 202}, {48, 146, 174}, {112, 210, 224}
local VEST, HAIR, CHEEK = {126, 64, 156}, {38, 28, 62}, {246, 140, 172}
local INK, PALE, PAPER = {46, 32, 82}, {196, 184, 236}, {250, 247, 255}

local BANDS = 14

local function sky_color(gc, i)
    local s = i / (BANDS - 1)
    gc:setColorRGB(lerp(SKY_TOP[1], SKY_BOTTOM[1], s), lerp(SKY_TOP[2], SKY_BOTTOM[2], s),
                   lerp(SKY_TOP[3], SKY_BOTTOM[3], s))
end

local function sky(gc, w, h, t)
    for i = 0, BANDS - 1 do
        sky_color(gc, i)
        gc:fillRect(0, floor(h * i / BANDS), w, floor(h / BANDS) + 1)
    end
    for _, st in ipairs(stars) do
        local b = 150 + 100 * sin(t * st.speed + st.phase)
        gc:setColorRGB(b, b, min(255, b + 40))
        if st.big and b > 200 then
            sparkle(gc, st.x, st.y, 3)
        else
            gc:fillRect(st.x, st.y, 1, 1)
        end
    end
end

local function moon(gc, x, y, h)
    gc:setColorRGB(250, 236, 170)
    disc(gc, x, y, 11)
    sky_color(gc, floor((y - 3) / (h / BANDS)))       -- the bite, in the sky's colour behind it
    disc(gc, x + 5, y - 3, 10)
end

local function lamp(gc, x, y)
    gc:setColorRGB(22, 14, 40)
    oval(gc, x + 4, y + 13, 30, 4)                      -- shadow
    color(gc, GOLD_DARK)
    oval(gc, x, y + 9, 12, 4)                           -- foot
    gc:setPen("thick", "smooth")
    gc:drawArc(x - 31, y - 8, 18, 14, 90, 180)          -- handle
    gc:setPen("thin", "smooth")
    color(gc, GOLD)
    gc:fillPolygon({x + 16, y - 3, x + 36, y - 12, x + 40, y - 11, x + 20, y + 5})  -- spout
    oval(gc, x, y, 24, 9)                               -- body
    color(gc, GOLD_DARK)
    oval(gc, x - 2, y - 8, 10, 3)                       -- lid
    color(gc, GOLD)
    disc(gc, x - 2, y - 12, 3)                          -- knob
    color(gc, GOLD_LIGHT)
    oval(gc, x - 9, y - 3, 7, 2)                        -- shine
end

-- Smoke curling from the lamp's spout up into the djinn's tail.
local function smoke(gc, x0, y0, x1, y1, t)
    local n = 14
    for k = 0, n do
        local s = k / n
        local cx = lerp(lerp(x0, x0 + 14, s), lerp(x0 + 14, x1, s), s) + sin(t * 3 + s * 7) * 4 * (1 - s)
        local cy = lerp(lerp(y0, y0 - 6, s), lerp(y0 - 6, y1, s), s)
        gc:setColorRGB(lerp(176, BODY[1], s), lerp(150, BODY[2], s), lerp(226, BODY[3], s))
        disc(gc, cx, cy, 2 + 9 * s)
    end
end

-- The djinn himself. `pose`: idle, think, point, cheer. `face`: smile, hmm, grin, surprised, dizzy, sad.
local function djinn(gc, gx, gy, t, pose, face)
    local sway = sin(t * 2) * 3
    -- arms behind the body
    color(gc, BODY_SHADE)
    if pose == "cheer" then
        gc:fillPolygon({gx - 18, gy + 18, gx - 23, gy + 24, gx - 32, gy - 2, gx - 26, gy - 5})
        gc:fillPolygon({gx + 18, gy + 18, gx + 23, gy + 24, gx + 32, gy - 2, gx + 26, gy - 5})
        color(gc, FACE)
        disc(gc, gx - 30, gy - 5, 4)
        disc(gc, gx + 30, gy - 5, 4)
    end
    -- torso
    color(gc, BODY)
    disc(gc, gx - 17, gy + 21, 6)
    disc(gc, gx + 17, gy + 21, 6)
    gc:fillPolygon({gx - 21, gy + 18, gx + 21, gy + 18, gx + 11, gy + 44, gx - 11, gy + 44})
    color(gc, VEST)
    gc:fillPolygon({gx - 20, gy + 18, gx - 5, gy + 18, gx - 8, gy + 38, gx - 13, gy + 38})
    gc:fillPolygon({gx + 20, gy + 18, gx + 5, gy + 18, gx + 8, gy + 38, gx + 13, gy + 38})
    color(gc, GOLD)
    gc:drawLine(gx - 5, gy + 18, gx - 8, gy + 38)
    gc:drawLine(gx + 5, gy + 18, gx + 8, gy + 38)
    gc:fillRect(gx - 12, gy + 38, 24, 3)
    -- arms in front
    if pose == "idle" then
        color(gc, BODY_SHADE)
        oval(gc, gx, gy + 29, 18, 5)
        color(gc, FACE)
        disc(gc, gx - 15, gy + 29, 4)
        disc(gc, gx + 15, gy + 29, 4)
        color(gc, GOLD)
        gc:fillRect(gx - 11, gy + 26, 2, 6)
        gc:fillRect(gx + 9, gy + 26, 2, 6)
    elseif pose == "think" then
        color(gc, BODY_SHADE)
        oval(gc, gx - 3, gy + 31, 15, 4)
        gc:fillPolygon({gx + 12, gy + 31, gx + 18, gy + 27, gx + 9, gy + 13, gx + 4, gy + 16})
        color(gc, FACE)
        disc(gc, gx - 16, gy + 31, 4)
        disc(gc, gx + 6, gy + 14, 4)
    elseif pose == "point" then
        color(gc, BODY_SHADE)
        oval(gc, gx - 4, gy + 30, 14, 4)
        gc:fillPolygon({gx + 14, gy + 20, gx + 19, gy + 26, gx + 38, gy + 14, gx + 35, gy + 9})
        color(gc, FACE)
        disc(gc, gx - 16, gy + 30, 4)
        disc(gc, gx + 38, gy + 11, 4)
    end
    -- head
    color(gc, FACE)
    disc(gc, gx - 16, gy + 1, 4)
    disc(gc, gx + 16, gy + 1, 4)
    disc(gc, gx, gy, 16)
    color(gc, GOLD)
    disc(gc, gx + 17, gy + 6, 2)                        -- earring
    color(gc, HAIR)
    oval(gc, gx, gy - 14, 9, 4)
    for k = 0, 7 do                                     -- a ponytail curling off the crown
        local s = k / 7
        disc(gc, gx + 2 + s * 13 + sway * s, gy - 18 - sin(s * pi) * 10 - s * 3, 4.5 - s * 2.6)
    end
    color(gc, GOLD)
    oval(gc, gx + 3, gy - 19, 3.5, 2)
    -- cheeks
    color(gc, CHEEK)
    oval(gc, gx - 10, gy + 6, 3, 2)
    oval(gc, gx + 10, gy + 6, 3, 2)
    -- eyes
    local blink = (t % 3.7) < 0.13 and face ~= "dizzy" and face ~= "grin"
    local lookx, looky = 0, 0
    if face == "hmm" then
        lookx, looky = sin(t * 1.7) > 0 and 1.5 or -1.5, -2
    elseif pose == "point" or pose == "idle" then
        lookx = (t % 6) < 2 and 1.5 or 0                -- glances at the speech bubble now and then
    end
    for _, ex in ipairs({gx - 6, gx + 6}) do
        local ey = gy
        if blink or face == "sad" then
            color(gc, INK)
            gc:drawArc(ex - 4, ey - 1, 8, 4, 180, 180)
        elseif face == "grin" then
            color(gc, INK)
            gc:setPen("medium", "smooth")
            gc:drawArc(ex - 4, ey - 2, 8, 7, 0, 180)
            gc:setPen("thin", "smooth")
        elseif face == "dizzy" then
            color(gc, INK)
            local r = 2 + sin(t * 8) * 0.5
            gc:drawArc(ex - 4, ey - 4, 8, 8, (t * 400) % 360, 270)
            gc:drawArc(ex - r, ey - r, 2 * r, 2 * r, (t * 400 + 180) % 360, 270)
        else
            local big = face == "surprised" and 1 or 0
            gc:setColorRGB(255, 255, 255)
            oval(gc, ex, ey, 4 + big, 5 + big)
            color(gc, INK)
            disc(gc, ex + lookx, ey + looky + 0.5, face == "surprised" and 1.5 or 2.2)
            gc:setColorRGB(255, 255, 255)
            gc:fillRect(ex + lookx - 1, ey + looky - 1, 1, 1)
        end
    end
    -- eyebrows
    color(gc, HAIR)
    if face == "hmm" then
        gc:drawLine(gx - 9, gy - 8, gx - 3, gy - 7)
        gc:drawLine(gx + 3, gy - 9, gx + 9, gy - 10)
    elseif face == "surprised" or face == "grin" then
        gc:drawArc(gx - 10, gy - 11, 8, 4, 0, 180)
        gc:drawArc(gx + 2, gy - 11, 8, 4, 0, 180)
    end
    -- mouth
    gc:setColorRGB(126, 42, 78)
    if face == "grin" then
        gc:fillArc(gx - 6, gy + 2, 12, 10, 180, 180)
    elseif face == "surprised" or face == "dizzy" then
        oval(gc, gx, gy + 9, 2.5, 3)
    elseif face == "hmm" then
        gc:drawLine(gx - 3, gy + 9, gx + 3, gy + 8)
    elseif face == "sad" then
        gc:drawArc(gx - 5, gy + 8, 10, 6, 0, 180)
    else
        gc:setPen("medium", "smooth")
        gc:drawArc(gx - 5, gy + 2, 10, 8, 180, 180)
        gc:setPen("thin", "smooth")
    end
end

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
    gc:setColorRGB(28, 18, 58)
    rounded(gc, x + 2, y + 3, w, h, 10)
    color(gc, PAPER)
    gc:fillPolygon({x + 4, y + h * 0.5 - 8, x + 4, y + h * 0.5 + 8, tx, ty})
    rounded(gc, x, y, w, h, 10)
end

-- Key caps along the bottom, e.g. {{"Y", "yes"}, {"N", "no"}}.
local function keys(gc, list, w, y)
    local total = 0
    for _, k in ipairs(list) do
        gc:setFont("sansserif", "b", 9)
        local cap = math.max(14, gc:getStringWidth(k[1]) + 8)
        gc:setFont("sansserif", "r", 9)
        total = total + cap + 4 + gc:getStringWidth(k[2]) + 12
    end
    local x = (w - total + 12) / 2
    gc:setFont("sansserif", "b", 9)
    for _, k in ipairs(list) do
        local cap = math.max(14, gc:getStringWidth(k[1]) + 8)
        gc:setColorRGB(232, 226, 250)
        rounded(gc, x, y, cap, 14, 3)
        color(gc, INK)
        centered(gc, k[1], x + cap / 2, y)
        color(gc, PALE)
        gc:setFont("sansserif", "r", 9)
        gc:drawString(k[2], x + cap + 4, y, "top")
        gc:setFont("sansserif", "b", 9)
        x = x + cap + 4 + gc:getStringWidth(k[2]) + 12
    end
end

local function sparkles(gc, cx, cy, t, count, radius)
    for i = 1, count do
        local a = i * 2 * pi / count + t * 0.6
        local twinkle = (sin(t * 5 + i * 1.7) + 1) / 2
        gc:setColorRGB(255, lerp(200, 245, twinkle), lerp(120, 200, twinkle))
        sparkle(gc, cx + cos(a) * radius, cy + sin(a) * radius * 0.8, 1.5 + 2.5 * twinkle)
    end
end

-- game flow ----------------------------------------------------------------------------

local function think()
    set_state("thinking")
    think_started, think_done = ms(), nil
    local _, _, total = collect_active()
    conf = 1 / total
    search = (not should_guess(total)) and new_search() or nil
end

local function new_game()
    reset_game()
    note, mood = nil, nil
    think()
end

local function react(m, seconds)
    mood, mood_until = m, now() + seconds
end

local function undo()
    if undo_move() then note = "Undone." else note = "Nothing to undo." end
    think()
end

function on.timer()
    if state == "thinking" then
        if search and not search.done then
            local t0 = ms()
            repeat search_step(search, 12000) until search.done or ms() - t0 > 70
        end
        if (not search or search.done) and not think_done then think_done = ms() end
        if think_done and ms() - think_started >= 350 then  -- linger a beat so he visibly thinks
            think_ms = think_done - think_started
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
            apply_answer(current_q, ch == "y")
            think()
        elseif ch == "s" or ch == "?" then
            skip_question(current_q)
            note = "Skipped that one."
            react("shrug", 1)
            think()
        elseif ch == "u" then
            undo()
        end
    elseif state == "guess" then
        if ch == "y" then
            set_state("won")
        elseif ch == "n" then
            reject_guess(current_guess)
            if num_asked > MAX_QUESTIONS then
                set_state("lost")
            else
                note = "Hmm! Let me keep asking..."
                react("surprised", 1.4)
                think()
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
        set_state("title")
        platform.window:invalidate()
    end
end

-- painting -----------------------------------------------------------------------------

local function status_bar(gc, w)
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
    color(gc, PALE)
    gc:drawString(label, 8, 4, "top")
    if sub then
        local x = 8 + gc:getStringWidth(label) + 4
        gc:setFont("sansserif", "r", 9)
        gc:setColorRGB(130, 118, 180)
        gc:drawString(sub, x, 4, "top")
    end
    -- how sure the djinn is
    local bx, bw = w - 88, 70
    gc:setColorRGB(52, 40, 96)
    rounded(gc, bx, 7, bw, 7, 3)
    color(gc, GOLD)
    local fill = floor(bw * min(conf, 1))
    if fill > 6 then rounded(gc, bx, 7, fill, 7, 3) end
    sparkle(gc, w - 10, 10, 4)
    if think_ms then
        gc:setFont("sansserif", "r", 7)
        gc:setColorRGB(120, 110, 170)
        gc:drawString(("%.1fs"):format(think_ms / 1000), bx - 24, 6, "top")
    end
end

function on.paint(gc)
    local w, h = platform.window:width(), platform.window:height()
    local t = now()
    sky(gc, w, h, t)
    gc:setPen("thin", "smooth")

    local lx, ly = 46, h - 30                          -- lamp
    local bob = sin(t * 2.2) * 3
    local gx, gy = 62, 70 + bob                        -- djinn's head

    if state == "title" then
        moon(gc, w - 34, 34, h)
        local rise = min(1, (t - state_since) / 1.2)
        rise = 1 - (1 - rise) ^ 3
        gy = lerp(ly - 10, 70, rise) + bob * rise
        smoke(gc, lx + 39, ly - 11, gx, gy + 44, t)
        lamp(gc, lx, ly)
        djinn(gc, gx, gy, t, "idle", "smile")
        color(gc, GOLD)
        gc:setFont("serif", "b", 24)
        centered(gc, "DJINN", 210, 52)
        color(gc, PALE)
        gc:setFont("sansserif", "r", 11)
        centered(gc, "Think of any thing at all.", 210, 96)
        centered(gc, "I'll read your mind.", 210, 113)
        if (t % 1.4) < 1 then
            gc:setFont("sansserif", "b", 10)
            gc:setColorRGB(240, 220, 150)
            centered(gc, "press enter", 210, 150)
        end
        return
    end

    status_bar(gc, w)
    smoke(gc, lx + 39, ly - 11, gx, gy + 44, t)
    lamp(gc, lx, ly)

    local transient = mood and now() < mood_until and mood or nil
    local bx, by, bw, bh = 122, 26, w - 130, 120
    local footer = h - 20

    if state == "thinking" then
        djinn(gc, gx, gy, t, "think", transient == "surprised" and "surprised" or "hmm")
        for i = 1, 3 do                                -- thought bubbles drifting up
            local s = ((t * 0.8 + i / 3) % 1)
            gc:setColorRGB(220, 214, 245)
            disc(gc, gx + 22 + s * 22, gy - 20 - s * 18, 1.5 + i)
        end
        bubble(gc, bx + 6, by + 34, 104, 44, gx + 24, gy - 6)
        color(gc, INK)
        gc:setFont("sansserif", "i", 16)
        local dots = ("..."):sub(1, floor(t * 3) % 4)
        gc:drawString("Hmm" .. dots, bx + 24, by + 46, "top")
    elseif state == "question" then
        djinn(gc, gx, gy, t, "idle", transient == "shrug" and "hmm" or "smile")
        gc:setFont("sansserif", "b", 16)
        local lines, lh, size = wrap(gc, QUESTIONS[current_q], bw - 24), 21, 16
        if #lines > 4 or (note and #lines > 3) then
            gc:setFont("sansserif", "b", 12)
            lines, lh, size = wrap(gc, QUESTIONS[current_q], bw - 24), 16, 12
        end
        local fit = math.max(64, 24 + #lines * lh + (note and 16 or 0))   -- the bubble hugs the text
        bubble(gc, bx, by, bw, fit, gx + 22, gy - 2)
        local text_y = by + 12
        if note then
            gc:setFont("sansserif", "i", 9)
            gc:setColorRGB(130, 110, 170)
            gc:drawString(note, bx + 12, text_y, "top")
            text_y = text_y + 16
        end
        color(gc, INK)
        gc:setFont("sansserif", "b", size)
        for i, line in ipairs(lines) do gc:drawString(line, bx + 12, text_y + (i - 1) * lh, "top") end
        keys(gc, {{"Y", "yes"}, {"N", "no"}, {"S", "skip"}, {"U", "undo"}}, w, footer)
    elseif state == "guess" then
        djinn(gc, gx, gy, t, "point", "grin")
        sparkles(gc, gx, gy + 6, t, 6, 34)
        bubble(gc, bx, by, bw, bh, gx + 40, gy + 8)
        gc:setFont("sansserif", "r", 12)
        gc:setColorRGB(110, 92, 150)
        centered(gc, "I think it's...", bx + bw / 2, by + 16)
        color(gc, INK)
        gc:setFont("serif", "b", 24)
        local name = OBJECTS[current_guess]
        if gc:getStringWidth(name) > bw - 20 then gc:setFont("serif", "b", 16) end
        local lines = wrap(gc, name, bw - 20)
        for i, line in ipairs(lines) do centered(gc, line, bx + bw / 2, by + 42 + (i - 1) * 28) end
        keys(gc, {{"Y", "yes!"}, {"N", "no"}, {"U", "undo"}}, w, footer)
    elseif state == "won" then
        local jump = abs(sin(t * 5)) * 8
        djinn(gc, gx, gy - jump, t, "cheer", "grin")
        sparkles(gc, gx, gy - jump + 6, t, 10, 44)
        bubble(gc, bx, by, bw, bh, gx + 24, gy - jump - 4)
        color(gc, INK)
        gc:setFont("serif", "b", 24)
        centered(gc, "I knew it!", bx + bw / 2, by + 16)
        gc:setFont("sansserif", "b", 12)
        local lines = wrap(gc, OBJECTS[current_guess], bw - 24)
        for i, line in ipairs(lines) do centered(gc, line, bx + bw / 2, by + 52 + (i - 1) * 16) end
        gc:setFont("sansserif", "r", 11)
        gc:setColorRGB(110, 92, 150)
        local n = num_asked
        centered(gc, ("in %d question%s"):format(n, n == 1 and "" or "s"), bx + bw / 2, by + 56 + #lines * 16)
        keys(gc, {{"enter", "play again"}}, w, footer)
    elseif state == "lost" then
        djinn(gc, gx + sin(t * 3) * 3, gy, t, "idle", "dizzy")
        bubble(gc, bx, by + 14, bw, 84, gx + 22, gy - 2)
        color(gc, INK)
        gc:setFont("serif", "b", 16)
        centered(gc, "You stumped me!", bx + bw / 2, by + 34)
        gc:setFont("sansserif", "r", 11)
        gc:setColorRGB(110, 92, 150)
        centered(gc, "Well played, mortal.", bx + bw / 2, by + 62)
        keys(gc, {{"enter", "play again"}}, w, footer)
    end
end

-- For desktop previews of the screens.
function ui_state() return state, current_q, current_guess end

timer.start(0.06)
