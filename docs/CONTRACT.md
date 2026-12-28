# API contract

This file is the agreement between the API (`prediction-api`), the website (`kuriftu-resort`) and the training job
(`resort-forecast-system`). If code and this file differ, one of them is a bug.

## Rules for every endpoint

- **Login.** `Authorization: Bearer <Supabase access token>`. The API checks the signature, then reads the role from
  `app_users`. No row or an inactive row = `403`. No token or a bad token = `401`.
- **Roles.** `owner`, `manager`, `staff`. A new route without a role stops the server from starting.
- **Dates** are `YYYY-MM-DD` in the resort's own day (Africa/Addis_Ababa). Times are `HH:MM`. Timestamps are ISO with a zone.
- **Lists of days** cover at most 400 days. `end_date` must not be before `start_date` (`422`).
- **Errors** are always `{"error": {"code": "...", "message": "simple English", "fields": {"name": "what is wrong"}}}`.
  `fields` is only there for `422`. Raw database or Python errors are never returned.
  Codes: `not_logged_in` 401, `no_access` 403, `not_found` 404, `invalid` 422, `conflict` 409, `too_many_requests` 429,
  `needs_setup` 409, `no_model` 503, `service_down` 503, `server_error` 500.
  `"unsure": true` means: the change was sent, but no answer came back. It may be saved. Never call that "not saved".
- **Cache.** Every answer has `Cache-Control: no-store`.
- **Missing numbers are `null`, never 0.** The website shows "Not set" or "Not enough data yet".
- Departments: `housekeeping`, `front_desk`, `f_and_b`, `maintenance` (owner may add more). Never `f_b`.
- Shift templates: morning `08:00-16:00`, evening `14:00-22:00`, night `22:00-06:00`. Other times are allowed.

## Endpoints

O = owner, M = manager, S = staff.

| Method and path | Who | Screen |
|---|---|---|
| `GET /health` | public | none (Render liveness). Returns only `{"status":"ok"}` |
| `GET /me` | O M S | all |
| `GET /today` | O M | Today |
| `GET /forecast?days=30` (1-365) | O M | Forecast and prices |
| `POST /override` · `DELETE /override/{date}` | O M | Forecast and prices |
| `GET /pricing?days=30` | O M | Forecast and prices |
| `POST /pricing/approve` · `DELETE /pricing/approve/{date}/{room_type}` | O M | Forecast and prices |
| `GET /pricing/rules` · `PUT /pricing/rules` · `DELETE /pricing/rules/{room_type}` | O M | Forecast and prices |
| `GET /occupancy?start_date&end_date` · `PUT /occupancy` | O M | Revenue (enter actual rooms) |
| `GET /revenue?start_date&end_date` | O M | Revenue |
| `GET /events?start_date&end_date` · `POST /events` · `PUT /events/{id}` · `DELETE /events/{id}` | O M | Forecast and prices |
| `GET /holidays?start_date&end_date` | O M | Forecast and prices, Schedule |
| `GET /staff?include_inactive=false` · `POST /staff` · `PUT /staff/{id}` · `DELETE /staff/{id}` | O M | Staff |
| `GET /staffing?start_date&end_date` · `POST /staffing/override` · `DELETE /staffing/override/{date}/{department}` | O M | Schedule |
| `GET /schedule?start_date&end_date` | O M | Schedule |
| `POST /schedule/generate` · `POST /schedule/publish` | O M | Schedule |
| `POST /schedule/shifts` · `PUT /schedule/shifts/{id}` · `DELETE /schedule/shifts/{id}` | O M | Schedule |
| `GET /my/shifts?start_date&end_date` | O M S | My shifts |
| `GET /promotions` · `POST /promotions` · `PUT /promotions/{id}` · `DELETE /promotions/{id}` | O M | Promotions |
| `GET /feedback?start_date&end_date&sentiment` · `POST /feedback` | O M | Feedback |
| `GET /notifications?limit=50` · `PUT /notifications/{id}/read` · `PUT /notifications/read-all` · `DELETE /notifications/{id}` · `DELETE /notifications/clear-all` | O M S (own) | Notifications |
| `GET /notification-preferences` · `PUT /notification-preferences` | O M S (own) | Notifications |
| `GET /audit-log?start_date&end_date&actor&action&limit=50&offset=0` | O M | Audit log |
| `GET /exports/{kind}?start_date&end_date&format=csv\|pdf` | O M | each page. kind: `forecast`, `occupancy`, `schedule`, `feedback`, `promotions` |
| `GET /settings` · `PUT /settings` | O | Settings |
| `GET /settings/staffing-rules` · `PUT /settings/staffing-rules` | O | Settings |
| `GET /users` · `POST /users/invite` · `PUT /users/{user_id}` · `POST /users/{user_id}/reset-link` | O | Settings, People and access |
| `GET /backup` | O | Settings |
| `GET /system` | O | Settings |
| `GET /model` | O M | Forecast, Settings |
| `POST /model/activate` `{version}` · `POST /model/rollback` | O | Settings |
| `POST /model/reload` `{version}` | training job, header `X-Api-Token` | none. Not a person: a separate secret, compared in constant time |
| `POST /chat/ticket` | O M | Assistant |
| `WS /ws/chat?ticket=...` | O M, by single-use ticket (60 seconds) and allowed Origin | Assistant |

`/docs` and `/openapi.json` are off unless `APP_ENV=development`.

## Shapes

```ts
type Role = 'owner'|'manager'|'staff'; type Demand = 'low'|'medium'|'high'
// GET /me
{ user_id, email, full_name, role: Role, staff_id: number|null, today: 'YYYY-MM-DD', currency: string }

// Missing setup, used by several answers. key e.g. 'total_rooms', 'hourly_rate', 'pricing_rules', 'model'
type Missing = { key: string, message: string, href: string }[]

// GET /forecast
{ today, total_rooms: number|null, missing: Missing,
  thresholds: { low: number, peak: number },            // percent of rooms
  model: ModelInfo|null,
  days: ForecastDay[] }
type ForecastDay = { date, weekday: 'Monday'.., model_rooms: number, rooms: number, lower: number|null, upper: number|null,
  source: 'forecast'|'manager', occupancy_pct: number|null, demand: Demand|null,
  events: string[], holiday: { name: string, tentative: boolean }|null,
  override: { rooms, reason, by, at }|null }
// lower/upper are ROOMS, null when a manager set the number. All room numbers are capped at total_rooms.
type ModelInfo = { version, trained_at, data_from, data_to, row_count, status:'candidate'|'current'|'previous'|'rejected',
  metrics: { mae, wape, coverage, baseline_mae, baseline_wape, baseline_name, folds, data_is_invented?: boolean }, activated_at, note }

// POST /override   -> { ok: true }
{ date, rooms: number (0..total_rooms), reason: string (1-500) }

//  metrics: wape, baseline_wape and coverage are shares: 0.10 = 10%. mae is rooms. (accuracy.wape in /revenue is already a percent.)

// GET /pricing
{ today, currency, missing: Missing, room_types: string[],
  rows: { date, weekday, occupancy_pct, demand, room_type, suggested_price: number|null, reasons: string[],
          steps: { label: string, multiplier: number }[], base_rate: number,
          approved: { price, suggested_price: number|null (when it was approved), note, by, at }|null }[] }
// POST /pricing/approve  -> { ok: true }.  The API stores its own suggested price; it does not trust one from the browser.
{ date, room_type, approved_price: number (>0), note?: string (<=500) }
// GET /pricing/rules -> { rules: Rule[] }   PUT body is one Rule -> { ok: true }
type Rule = { room_type, base_rate, low_demand_multiplier, medium_demand_multiplier, high_demand_multiplier, weekend_multiplier, holiday_multiplier, is_active }

// GET /occupancy -> { total_rooms, days: { date, rooms_sold: number|null, average_rate: number|null, updated_by, updated_at }[] } (only stored days)
// PUT /occupancy -> { ok: true }   today or earlier only
{ date, rooms_sold: number (0..total_rooms), average_rate?: number|null }

// GET /revenue    (never mixes actual and forecast; each day also has set_by_manager: boolean)
{ start_date, end_date, today, currency, total_rooms, missing: Missing,
  actual:   { days: number, revenue: number|null, rooms_sold: number|null, average_rate: number|null, occupancy_pct: number|null, revpar: number|null, days_without_rate: number },
  forecast: { days: number, revenue: number|null, rooms: number|null, average_rate: number|null, occupancy_pct: number|null, days_without_price: number }, // a day has a price only when every active room type is approved; // days after the last actual, from today on
  labour:   { planned_cost: number|null, message: string|null },
  accuracy: { status: 'ok'|'not_enough_data', days: number, needed_days: 14, mae: number|null, wape: number|null, message: string },
  days: { date, kind: 'actual'|'forecast'|'none', rooms: number|null, occupancy_pct: number|null, average_rate: number|null, revenue: number|null,
          forecast_before: number|null, forecast_made_on: date|null }[] }

// GET /events -> { events: Event[] }      POST/PUT body: Event without id
type Event = { id, date, event_name, event_type: string|null, expected_impact: 'low'|'medium'|'high'|null, description: string|null }
// GET /holidays -> { holidays: { date, name, tentative: boolean }[] }

// GET /staff -> { staff: Staff[] }        POST/PUT body: Staff without staff_id, is_active optional in PUT. PUT may send only changed fields.
type Staff = { staff_id: number, name, email: string|null, department, role: string|null, hourly_rate: number|null, is_active: boolean, availability: Availability|null, has_account: boolean }
type Availability = { days_off?: ('mon'|'tue'|'wed'|'thu'|'fri'|'sat'|'sun')[], shifts?: ('morning'|'evening'|'night')[], max_hours_week?: number (1..48) }

// GET /staffing -> { missing: Missing, days: { date, rooms, source:'forecast'|'manager', departments: { department, recommended, approved: number|null, needed, reason: string|null }[], cost: number|null }[] }
// POST /staffing/override -> { ok: true }
{ date, department, approved_count: number (0..500), reason: string (1-500) }

// GET /schedule
{ start_date, end_date, missing: Missing,
  shifts: Shift[], staff: { staff_id, name, department, role, availability }[],
  coverage: { date, department, needed: number|null, assigned: number }[],
  draft_count: number, published_count: number, email: { enabled: boolean, message: string } }
type Shift = { id: number, staff_id: number, staff_name: string, staff_active: boolean, department, date, shift_start:'HH:MM', shift_end:'HH:MM', status:'draft'|'published', source:'legacy'|'generated'|'manual', warnings: string[] (in GET /schedule: broken rules) }
// DELETE /staff/{id} -> { ok, future_shifts: number }. Shifts of a switched-off person stay, but do not count as staffed.
// POST /schedule/generate { start_date, end_date } (max 14 days, not in the past)
//  -> { created: number, kept: number, unfilled: { date, department, missing: number, reason: string }[] }   Saves drafts.
//  Keeps published shifts and shifts added or changed by hand. Replaces old generated drafts.
// POST /schedule/publish { start_date, end_date } -> { published: number, message: string, email: { enabled, sent: number, failed: number } }
//  message is "Published. Emails are not set up." while the email adapter is off.
// POST /schedule/shifts { staff_id, date, shift_start, shift_end, department? } -> { shift: Shift, warnings: string[] }
// PUT  /schedule/shifts/{id} any of the same fields -> { shift, warnings }     409 conflict when that person already has a shift that day
//  Changing a published shift is visible to the staff member at once.
// GET /my/shifts -> { linked: boolean, shifts: { id, date, shift_start, shift_end, department, published_at, changed_at: string|null }[] }

// GET /promotions -> { promotions: Promotion[] }
type Promotion = { id: number, title, description: string|null, start_date, end_date, discount_percent (0-100], room_types: string[], is_active: boolean }
// GET /feedback -> { feedback: { id, date, guest_name: string|null, rating: 1..5, comment, sentiment:'positive'|'neutral'|'negative', source:'email'|'survey'|'admin' }[] }
// POST /feedback: the same without id. It never accepts room numbers.

// GET /notifications -> { unread: number, notifications: { id, type, title, message, related_url: string|null, is_read, created_at }[] }
// DELETE /notifications/clear-all removes all READ notifications -> { ok, removed: number }
// GET/PUT /notification-preferences { preferences: { notification_type: NType, label, is_enabled, channel:'in_app'|'email' }[], email_available: boolean }
type NType = 'schedule_published'|'peak_demand_alert'|'feedback_negative'|'override_confirmation'|'low_occupancy_alert'

// GET /audit-log -> { total: number, entries: { id, at, actor: string, actor_role: string|null, action: string, details: object }[] }
//  action: '<table>.insert|update|delete', 'schedule.generated', 'schedule.published', 'model.activated', 'backup.downloaded', 'export.downloaded', 'user.reset_link', ...
//  details.changed = { field: { from, to } } for updates, details.values for inserts and deletes.

// GET /settings -> { settings: { key: SKey, value: any, default: any (used until confirmed), confirmed: boolean, label, help, updated_by, updated_at }[] }
type SKey = 'total_rooms'(1-5000) | 'default_currency'('ETB'|'USD'|'EUR') | 'peak_demand_threshold'(1-100) | 'low_demand_threshold'(0-99) | 'weekend_days'(string[] of 'Monday'..)
//  total_rooms with confirmed=false is NOT used anywhere: value is the old number to check. PUT { settings: { key: value } } saves and confirms -> { ok: true }
// GET /settings/staffing-rules -> { rules: { department, guest_ratio (rooms per person), min_staff, max_staff: number|null, hourly_rate: number|null, rate_confirmed: boolean, required_role: string|null, is_active }[] }
//  PUT { rules: [...] } saves all of them and confirms the rates that are sent.

// GET /users -> { users: { user_id, email, full_name, role, staff_id, is_active, created_at }[] }
// POST /users/invite { email, full_name, role, staff_id?: number|null } -> { user_id, invite_link }   Shown once. No email is sent.
//   invite_link = `${SITE_URL}/accept-invite?token=<hashed token>`
// POST /users/{id}/reset-link -> { reset_link }   = `${SITE_URL}/reset-password?token=<hashed token>`
// PUT /users/{id} { full_name?, role?, staff_id?, is_active? } -> { ok }.  409 conflict if it would remove the last owner.

// GET /system -> { api, database, model, assistant, email: each { status:'ok'|'off'|'error', message } }
// GET /model -> { current: ModelInfo|null, versions: ModelInfo[] }

// GET /today
{ today, missing: Missing,
  occupancy: { rooms, occupancy_pct, source, demand, lower, upper, week: ForecastDay[7] } | null,
  decisions: { kind:'prices'|'price_check'|'schedule'|'unfilled'|'actuals'|'feedback', count: number, title: string, detail: string, href: string }[],
  on_shift: { staff_id, name, department, shift_start, shift_end, state: 'now'|'later'|'finished' }[],   // all published shifts of today, and those of last night that still run
  changes: AuditEntry[] (last 8), holiday, events: string[] }
```

## Chat

1. The website's server calls `POST /chat/ticket` with `{ session_id?: uuid }` -> `{ ticket, session_id, ws_url }`.
2. The browser opens `ws_url` + `/ws/chat?ticket=<ticket>`. A used, old or unknown ticket closes with code `4401`; a wrong Origin with `4403`.
3. Server first sends `{ type:'history', session_id, messages: {role, content, at}[] }` (newest 20, oldest first).
4. Browser sends `{ message: string }` (1-1000 characters).
5. Server sends `{ type:'answer', content, sources: { name: string, latest: date|null }[], at }` or
   `{ type:'error', code:'too_long'|'too_fast'|'daily_limit'|'assistant_down'|'empty', message }`.
   An error never contains database text. The assistant can only read.

## Training job

- Reads with its own database login (role `trainer`): `daily_occupancy(date,rooms_sold)`, `events(date,event_name,event_type,expected_impact)`.
- Uploads `versions/<version>/model.json` (Prophet's own JSON, no pickle) and `metadata.json` to Hugging Face, then inserts a `model_versions` row
  with the commit id (`hf_revision`), `file_path` and `sha256`, status `candidate`.
- Calls `POST /model/reload` `{version}`. The API downloads that exact commit, checks the SHA-256, loads the JSON, makes a test
  forecast, and only then makes it current. If any step fails it answers `422 invalid`, marks it `rejected` and keeps the last good model.
- Holidays file: `data/ethiopian_holidays.csv`, columns `ds,holiday,name,tentative,lower_window,upper_window,source`. The same file is in both Python repos.

## Website login (no API endpoint)

The Next.js server talks to Supabase Auth (`SUPABASE_URL`, `SUPABASE_ANON_KEY`, server only). It keeps the tokens in `httpOnly`, `Secure`, `SameSite=Lax`
cookies and never gives them to browser code. Browser calls go to `/api/<same path as above>`; the server adds the token.
Invite and reset pages post the token from the link to `POST {SUPABASE_URL}/auth/v1/verify` `{type:'invite'|'recovery', token_hash}`, then set the password with `PUT /auth/v1/user`.
