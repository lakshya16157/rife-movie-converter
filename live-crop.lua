-- Ultrawide screens: films that switch between letterboxed and full-frame scenes carry black bars in some
-- scenes only. Crop those bars while they last, so the picture fills the screen's height. The app runs
-- cropdetect (labelled @bars) on the decoded frames before frame generation, where frames are few and small.
-- cropdetect keeps the largest picture of its last 2 seconds, so a dark scene never crops real picture. A crop
-- changes only after two readings in a row that differ from it by at least 1% of the height, so the picture
-- does not jump on a single frame or a pixel of noise.
local pending, applied = nil, {top = 0, height = 0}

local function reading()
    local data = mp.get_property_native("vf-metadata/bars")
    local full = mp.get_property_number("video-dec-params/h")
    local y = data and tonumber(data["lavfi.cropdetect.y"])
    local h = data and tonumber(data["lavfi.cropdetect.h"])
    if not (y and h and full) or h < full / 2 then
        return nil -- no reading yet, or a black frame: keep what is shown
    end
    if full - h < full / 100 then
        return {top = 0, height = full, full = full} -- full frame
    end
    if math.abs(y - (full - y - h)) >= full / 100 then
        return nil -- letterbox bars match; unequal ones are a dark top or bottom of the picture itself
    end
    return {top = y, height = h, full = full}
end

local function differs(a, b)
    return math.abs(a.top - b.top) >= a.full / 100 or math.abs(a.height - b.height) >= a.full / 100
end

mp.add_periodic_timer(0.5, function()
    local now = reading()
    if now == nil then return end
    if pending and not differs(now, pending) and differs(now, applied) then
        local crop = ""
        if now.height < now.full then
            local scale = mp.get_property_number("video-params/h") / now.full -- frames may be upscaled after detection
            crop = string.format("%dx%d+0+%d", mp.get_property_number("video-params/w"),
                math.floor(now.height * scale / 2) * 2, math.floor(now.top * scale / 2) * 2)
        end
        mp.msg.info("black bars: crop " .. (crop == "" and "off" or crop))
        mp.set_property("video-crop", crop)
        applied = now
    end
    pending = now
end)
