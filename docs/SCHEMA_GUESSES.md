# Guesses about the live database

The schema was worked out from the code. Please compare each point with the real database.

| Guess | Why | If it is wrong |
|---|---|---|
| Table names are the defaults (`events`, `daily_occupancy`, ...) | The old code allowed other names by environment variable. The new code does not | `guest_feedback` was found and is copied by 0001. For others: rename the table |
| `staff.staff_id`, `events.id`, `promotions.id`, `feedback.id` are whole numbers | Used as `int`; promotions used text in the address | If `promotions.id` is a UUID, change the type in `routes_office.py` |
| `resort_settings.setting_value` is `jsonb` | One default is a list | Convert the column first |
| `promotions.room_types` is `text[]` | Sent as a list | If `jsonb`, it should still work; test it |
| `staff_schedule` times are `time` | Sent as `08:00` | If text, convert |
| Unique: `daily_occupancy(date)`, `resort_settings(setting_key)`, `pricing_approvals(date,room_type)` | Needed to save without duplicates | The check says `1 STOP`. (`pricing_rules` and `staffing_rules` are repaired by 0001) |
| `notifications.user_email` may be empty | New rows use `user_id` | Migration 0002 already allows it |
| `notification_preferences.user_email` may be empty | Same | Same |
| `events.event_name` | The old code also tried `name` | Rename |
| `ethiopian_holidays` | Its columns are not known | Not used any more: holidays come from `data/ethiopian_holidays.csv` |
| `actual_vs_predicted`, `staffing_ratios` | Kept, not used | Copy any good room numbers into `daily_occupancy` by hand |
