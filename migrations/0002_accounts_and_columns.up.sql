-- 0002: accounts, new columns and new tables. Adds only. Old columns stay.
begin;
create schema if not exists private;

create table public.app_users (
  user_id uuid primary key,
  email text not null unique,
  full_name text not null default '',
  role text not null check (role in ('owner','manager','staff')),
  staff_id integer references public.staff(staff_id), -- the same type as staff.staff_id in the live database
  is_active boolean not null default true,
  created_at timestamptz not null default now());

-- One spelling for each department. The old value is kept for the down step. Names in any alphabet stay different.
create or replace function private.norm_dept(v text) returns text language sql immutable as $$
  select case
    when k like '%front%' or k like '%reception%' then 'front_desk'
    when k like '%house%' then 'housekeeping'
    when k in ('f_b','f_and_b','fb') or k like '%restaurant%' or k like '%food%' then 'f_and_b'
    when k like '%maint%' then 'maintenance'
    when k='' then 'other'
    else left(k,40) end
  from (select trim(both '_' from regexp_replace(lower(v),'[^[:alnum:]]+','_','g')) k) x $$;
do $$ declare t text; begin
  foreach t in array array['staff','staff_schedule','staff_overrides'] loop
    execute format('alter table public.%I add column if not exists department_before text', t);
    execute format('update public.%I set department_before=department, department=private.norm_dept(department)
                    where department is not null and department<>private.norm_dept(department)', t);
  end loop; end $$;

-- Settings: a value counts only after the owner has confirmed it, because the old
-- code overwrote saved values with defaults every time Settings was opened.
alter table public.resort_settings add column confirmed_at timestamptz;

-- staffing_rules is now the only staffing table. staffing_ratios is kept, unused.
alter table public.staffing_rules alter column hourly_rate drop not null;
alter table public.staffing_rules
  add column is_active boolean not null default true,
  add column required_role text,
  add column rate_confirmed_at timestamptz,
  add column values_before jsonb;
update public.staffing_rules r set values_before = jsonb_build_object('guest_ratio',guest_ratio,'min_staff',min_staff,'max_staff',max_staff,'department',department);
update public.staffing_rules r set guest_ratio=coalesce(s.guest_ratio,r.guest_ratio), min_staff=coalesce(s.min_staff,r.min_staff), max_staff=s.max_staff, is_active=coalesce(s.is_active,true)
  from public.staffing_ratios s where private.norm_dept(s.department)=private.norm_dept(r.department);
-- If two old rows mean the same department, one is used and the other stays in the table, switched off.
update public.staffing_rules r set department=private.norm_dept(department) where department<>private.norm_dept(department)
  and not exists (select 1 from public.staffing_rules o where o.department<>r.department and private.norm_dept(o.department)=private.norm_dept(r.department)
    and (o.department=private.norm_dept(r.department) or o.department<r.department));
update public.staffing_rules set is_active=false where department<>private.norm_dept(department);

alter table public.staff_schedule
  add column status text not null default 'draft' check (status in ('draft','published')),
  add column source text not null default 'legacy' check (source in ('legacy','generated','manual')),
  add column published_at timestamptz,
  add column updated_at timestamptz;
create unique index staff_schedule_one_shift_a_day on public.staff_schedule(staff_id,date) where source<>'legacy';
create index staff_schedule_date on public.staff_schedule(date);

alter table public.pricing_approvals
  add column suggested_price numeric, add column note text, add column approved_by text, add column updated_at timestamptz;
-- Older prices for the same day and room move to a side table, so nothing is lost. The down step puts them back.
create table private.old_pricing_approvals as select * from public.pricing_approvals o where exists (
  select 1 from public.pricing_approvals n where n.date=o.date and n.room_type=o.room_type
    and (coalesce(n.created_at,'-infinity'),n.id)>(coalesce(o.created_at,'-infinity'),o.id));
delete from public.pricing_approvals where id in (select id from private.old_pricing_approvals);
create unique index if not exists pricing_approvals_date_room on public.pricing_approvals(date,room_type);

-- Now several rows for one day are normal: one is current, the others are the history. An old rule "one row a day" would block that.
create table private.old_unique_rules (tbl text, name text, how text);
do $$ declare r record; begin
  for r in select c.relname t, i.relname n, k.conname, coalesce(pg_get_constraintdef(k.oid),pg_get_indexdef(i.oid)) how
    from pg_index x join pg_class c on c.oid=x.indrelid join pg_class i on i.oid=x.indexrelid left join pg_constraint k on k.conindid=i.oid and k.contype in ('p','u')
    where c.relnamespace='public'::regnamespace and c.relname in ('forecast_overrides','staff_overrides') and x.indisunique and x.indpred is null
      and (select array_agg(a.attname::text) from pg_attribute a where a.attrelid=c.oid and a.attnum=any(x.indkey)) <@ array['date','department'] loop
    insert into private.old_unique_rules values (r.t, coalesce(r.conname,r.n), r.how);
    if r.conname is null then execute format('drop index public.%I', r.n); else execute format('alter table public.%I drop constraint %I', r.t, r.conname); end if;
  end loop; end $$;
-- The old upsert could store several rows for one day. Keep them all, but only one is current.
alter table public.forecast_overrides add column is_current boolean not null default true;
update public.forecast_overrides o set is_current=false where exists (
  select 1 from public.forecast_overrides n where n.date=o.date and (coalesce(n.created_at,'-infinity'),n.id)>(coalesce(o.created_at,'-infinity'),o.id));
create unique index forecast_overrides_one_current on public.forecast_overrides(date) where is_current;
alter table public.staff_overrides add column is_current boolean not null default true;
update public.staff_overrides o set is_current=false where exists (
  select 1 from public.staff_overrides n where n.date=o.date and n.department=o.department and (coalesce(n.updated_at,'-infinity'),n.id)>(coalesce(o.updated_at,'-infinity'),o.id));
create unique index staff_overrides_one_current on public.staff_overrides(date,department) where is_current;

alter table public.daily_occupancy add column updated_by text, add column updated_at timestamptz;
alter table public.promotions add column created_by text;
alter table public.feedback add column created_by text;
alter table public.events add column created_by text;
-- New rows belong to an account (user_id), not to an email address.
alter table public.notifications add column user_id uuid;
alter table public.notifications alter column user_email drop not null;
create index notifications_user on public.notifications(user_id,created_at desc);
alter table public.notification_preferences add column user_id uuid;
alter table public.notification_preferences alter column user_email drop not null;
create unique index notification_preferences_user_type on public.notification_preferences(user_id,notification_type) where user_id is not null;
alter table public.audit_log add column actor_id uuid, add column actor_role text;
create index audit_log_created on public.audit_log(created_at desc);
alter table public.chat_history add column user_id uuid;
create index chat_history_session on public.chat_history(user_id,session_id,id desc);

create table public.chat_tickets (
  ticket_hash text primary key, user_id uuid not null, expires_at timestamptz not null, used_at timestamptz);
create table public.chat_usage (
  user_id uuid not null, day date not null, questions int not null default 0, primary key (user_id,day));

-- What the model said, saved on the day it said it. Accuracy is measured only against this.
create table public.forecast_history (
  made_on date not null, target_date date not null, predicted_rooms numeric not null,
  lower_bound numeric, upper_bound numeric, model_version text not null, created_at timestamptz not null default now(),
  primary key (made_on,target_date));

create table public.model_versions (
  version text primary key, hf_repo text not null, hf_revision text not null, file_path text not null,
  sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
  trained_at timestamptz not null, data_from date not null, data_to date not null, row_count int not null,
  metrics jsonb not null, environment jsonb not null,
  status text not null default 'candidate' check (status in ('candidate','current','previous','rejected')),
  activated_at timestamptz, activated_by text, note text, created_at timestamptz not null default now());
create unique index model_versions_one_current on public.model_versions((true)) where status='current';

-- "not valid" checks new rows only, so old rows cannot block the migration.
alter table public.daily_occupancy add constraint occupancy_range check (rooms_sold>=0 and rooms_sold<=5000 and (adr is null or adr>=0)) not valid;
alter table public.pricing_approvals add constraint price_positive check (approved_price>0) not valid;
alter table public.promotions add constraint promo_dates check (end_date>=start_date) not valid;
alter table public.promotions add constraint promo_discount check (discount_percent>0 and discount_percent<=100) not valid;
alter table public.feedback add constraint feedback_rating check (rating between 1 and 5) not valid;
alter table public.forecast_overrides add constraint override_range check (new_prediction between 0 and 5000) not valid;

-- New tables are open to the public key in Supabase. Close them in this same transaction. 0003 then opens what each role needs.
do $$ declare t text; begin
  foreach t in array array['app_users','chat_tickets','chat_usage','forecast_history','model_versions'] loop
    execute format('alter table public.%I enable row level security', t);
    execute format('revoke all on public.%I from public, anon, authenticated', t); end loop; end $$;
commit;
