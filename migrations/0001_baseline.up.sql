-- 0001 BASELINE: brings the live tables to the shape the next migrations need.
-- Missing tables are made. Existing tables keep all their rows and get what is missing:
--   events.id and events.description, columns that may be empty, one row per department (staffing_rules) and per room type (pricing_rules).
-- guest_feedback is copied into the new table "feedback". The old table is not changed.
-- It is one transaction. If something needs a person to decide, it stops with a list of reasons and changes NOTHING.
-- Run scripts/check_schema.sql first: it shows the same reasons without starting anything.
begin;
-- What was added, so the down step removes only that. Not in "public", so the web API cannot reach it.
create schema if not exists baseline_undo;
create table if not exists baseline_undo.added (what text not null, tbl text not null, name text not null default '', primary key (what,tbl,name));
create table if not exists baseline_undo.removed_rows (tbl text not null, old_row jsonb not null);
insert into baseline_undo.added(what,tbl) select 'table', t from unnest(array['daily_occupancy','events','ethiopian_holidays','staff','staff_schedule','staffing_rules','staffing_ratios','staff_overrides','pricing_rules','pricing_approvals','forecast_overrides','actual_vs_predicted','feedback','promotions','notifications','notification_preferences','audit_log','resort_settings','chat_history']) t
  where to_regclass('public.'||t) is null on conflict do nothing;

create table if not exists public.daily_occupancy (
  id bigserial primary key, date date not null unique,
  rooms_sold numeric, adr numeric, created_at timestamptz default now());
create table if not exists public.events (
  id bigserial primary key, date date not null, event_name text not null, event_type text,
  expected_impact text, source text, description text, created_at timestamptz default now());
create table if not exists public.ethiopian_holidays (
  id bigserial primary key, date date not null, holiday_name text not null, description text);
create table if not exists public.staff (
  staff_id bigserial primary key, name text not null, email text, department text not null, role text,
  hourly_rate numeric, availability jsonb, is_active boolean not null default true, created_at timestamptz default now());
create table if not exists public.staff_schedule (
  id bigserial primary key, staff_id bigint references public.staff(staff_id), date date not null,
  shift_start time not null, shift_end time not null, department text, created_by text, created_at timestamptz default now());
create table if not exists public.staffing_rules (
  id bigserial primary key, department text not null unique, guest_ratio numeric not null, min_staff int not null default 0,
  max_staff int, hourly_rate numeric);
create table if not exists public.staffing_ratios (
  id bigserial primary key, department text not null unique, guest_ratio numeric not null, min_staff int not null default 0,
  max_staff int, is_active boolean not null default true);
create table if not exists public.staff_overrides (
  id bigserial primary key, date date not null, department text not null, recommended_count int, approved_count int,
  reason text, updated_by text, updated_at timestamptz default now());
create table if not exists public.pricing_rules (
  id bigserial primary key, room_type text not null unique, base_rate numeric not null,
  low_demand_multiplier numeric not null default 1, medium_demand_multiplier numeric not null default 1,
  high_demand_multiplier numeric not null default 1, weekend_multiplier numeric not null default 1,
  holiday_multiplier numeric not null default 1, is_active boolean not null default true);
create table if not exists public.pricing_approvals (
  id bigserial primary key, date date not null, room_type text not null, approved_price numeric not null,
  created_at timestamptz default now(), unique (date, room_type));
create table if not exists public.forecast_overrides (
  id bigserial primary key, date date not null, original_prediction numeric, new_prediction numeric not null,
  reason text, created_by text, created_at timestamptz default now());
create table if not exists public.actual_vs_predicted (
  id bigserial primary key, date date not null unique, predicted numeric, actual numeric, error numeric,
  created_at timestamptz default now());
create table if not exists public.feedback (
  id bigserial primary key, date date not null, guest_name text, rating numeric, comment text, sentiment text,
  source text, created_at timestamptz default now());
create table if not exists public.promotions (
  id bigserial primary key, title text not null, description text, start_date date not null, end_date date not null,
  discount_percent numeric not null, room_types text[], is_active boolean not null default true, created_at timestamptz default now());
create table if not exists public.notifications (
  id bigserial primary key, user_email text, type text, title text, message text, related_url text,
  is_read boolean not null default false, created_at timestamptz default now());
create table if not exists public.notification_preferences (
  id bigserial primary key, user_email text, notification_type text not null, is_enabled boolean not null default true,
  channel text not null default 'in_app');
create table if not exists public.audit_log (
  id bigserial primary key, admin_email text, action text not null, details jsonb, ip_address text,
  created_at timestamptz default now());
create table if not exists public.resort_settings (
  setting_key text primary key, setting_value jsonb, description text, updated_by text, updated_at timestamptz default now());
create table if not exists public.chat_history (
  id bigserial primary key, session_id text not null, role text not null, content text not null,
  created_at timestamptz default now());

-- Close every table of this app now, old and new, not only in 0003. Without this, anybody with the public key can read a table
-- that has no row rules. Only the service key still works. The down step does NOT open them again, on purpose.
do $$ declare t text; begin
  for t in select c.relname from pg_class c where c.relnamespace='public'::regnamespace and c.relkind in ('r','p') and c.relname in (
    'daily_occupancy','events','ethiopian_holidays','staff','staff_schedule','staffing_rules','staffing_ratios','staff_overrides','pricing_rules','pricing_approvals','forecast_overrides','actual_vs_predicted','feedback','promotions','notifications','notification_preferences','audit_log','resort_settings','chat_history','guest_feedback') loop
    execute format('alter table public.%I enable row level security', t);
    execute format('revoke all on public.%I from public, anon, authenticated', t); end loop; end $$;

-- Columns that must be filled, although the app may leave them empty or does not know them.
create temp table must_fill on commit drop as
  select c.table_name::text t, c.column_name::text k, exists (select 1 from pg_index x join pg_attribute a on a.attrelid=x.indrelid and a.attnum=any(x.indkey)
      where x.indrelid=('public.'||quote_ident(c.table_name))::regclass and x.indisprimary and a.attname=c.column_name) as is_key
  from information_schema.columns c
    join (values
      ('events','date,event_name'),('daily_occupancy','date'),('staff','name,department,is_active'),
      ('staff_schedule','staff_id,date,shift_start,shift_end,department,created_by'),('staffing_rules','department,guest_ratio,min_staff'),
      ('staff_overrides','date,department,approved_count'),('forecast_overrides','date,new_prediction'),
      ('pricing_rules','room_type,base_rate,low_demand_multiplier,medium_demand_multiplier,high_demand_multiplier,weekend_multiplier,holiday_multiplier,is_active'),
      ('pricing_approvals','date,room_type,approved_price'),('promotions','title,start_date,end_date,discount_percent,room_types,is_active'),
      ('notifications','type,title,message,user_email'),('notification_preferences','notification_type,is_enabled,user_email'),
      ('audit_log','action,details,admin_email'),('resort_settings','setting_key,setting_value'),('chat_history','session_id,role,content'),
      ('feedback','date,rating,comment,sentiment')) w(t,filled) on w.t=c.table_name
    where c.table_schema='public' and c.is_nullable='NO' and c.is_identity='NO' and c.is_generated='NEVER'
      and (c.table_name||'.'||c.column_name=any(array['daily_occupancy.adr','events.event_type','events.expected_impact','events.description','staff.email','staff.role','staff.hourly_rate','staff.availability','staffing_rules.max_staff','staffing_rules.hourly_rate','staff_overrides.recommended_count','staff_overrides.reason','forecast_overrides.original_prediction','forecast_overrides.reason','promotions.description','feedback.guest_name','feedback.source','notifications.related_url'])
        or c.column_default is null and c.column_name<>all(string_to_array(w.filled,',')));

-- Reasons to stop. All are collected first, so they are seen in one go.
do $$ declare r record; stop text[] := '{}'; cols text[]; n bigint; begin
  -- Two different sets of values for one department or room type. Nobody but the owner knows which is right.
  for r in select 'staffing_rules' t, department k from public.staffing_rules x group by department having count(distinct to_jsonb(x)-'{id,created_at,updated_at}'::text[])>1
    union all select 'pricing_rules', room_type from public.pricing_rules x group by room_type having count(distinct to_jsonb(x)-'{id,created_at,updated_at}'::text[])>1 loop
    stop := stop || format('%s has several rows with different values for "%s". Choose one%s.', r.t, r.k, case when r.t='pricing_rules' then ' with scripts/choose_prices.sql' else ' and delete the others' end); end loop;
  for r in select * from must_fill where is_key loop
    stop := stop || format('%s.%s is part of the main key, but the app does not fill it. Give it a default.', r.t, r.k); end loop;
  -- A rule that allows only one event a day, one comment a day, and so on.
  for r in select c.relname t, i.relname k, pg_get_indexdef(i.oid) d from pg_index x join pg_class c on c.oid=x.indrelid join pg_class i on i.oid=x.indexrelid
    where c.relnamespace='public'::regnamespace and x.indisunique and c.relname in ('events','feedback','promotions','notifications','chat_history','audit_log')
      and (select array_agg(a.attname::text) from pg_attribute a where a.attrelid=c.oid and a.attnum=any(x.indkey))
          <@ array['date','title','type','user_email','session_id','role','action','event_type','guest_name','source'] loop
    stop := stop || format('%s has the unique rule %s, which is too strict: %s', r.t, r.k, r.d); end loop;
  if to_regclass('public.guest_feedback') is not null then
    execute 'select count(*) from public.guest_feedback' into n;
    select array_agg(column_name::text) into cols from information_schema.columns where table_schema='public' and table_name='guest_feedback';
    if n>0 and not cols @> array['date','rating','comment'] then
      stop := stop || format('guest_feedback has %s rows, but its columns are not the expected ones (date, rating, comment). It has: %s', n, array_to_string(cols,', '));
    elsif n>0 then
      execute 'select count(*) from public.guest_feedback where date is null or rating is null or rating::numeric not between 1 and 5' into n;
      if n>0 then stop := stop || format('guest_feedback has %s rows without a date, or with a rating that is not from 1 to 5.', n); end if;
    end if;
  end if;
  if stop<>'{}' then raise exception E'Nothing was changed. Solve this first:\n- %', array_to_string(stop,E'\n- '); end if; end $$;

-- The app leaves these empty when a value is not known, so they may be empty. No value changes.
do $$ declare r record; begin
  for r in select * from must_fill loop
    execute format('alter table public.%I alter column %I drop not null', r.t, r.k);
    insert into baseline_undo.added values ('may be empty',r.t,r.k) on conflict do nothing; end loop; end $$;

-- events: every row needs its own number, or the app cannot change or delete it.
do $$ begin
  if not exists (select 1 from information_schema.columns where table_schema='public' and table_name='events' and column_name='id') then
    alter table public.events add column id bigint generated by default as identity;
    insert into baseline_undo.added values ('column','events','id');
    if exists (select 1 from pg_constraint where conrelid='public.events'::regclass and contype='p')
      then alter table public.events add constraint events_id_unique unique (id);
      else alter table public.events add constraint events_id_unique primary key (id); end if;
  end if;
  if not exists (select 1 from information_schema.columns where table_schema='public' and table_name='events' and column_name='description') then
    alter table public.events add column description text;
    insert into baseline_undo.added values ('column','events','description');
  end if; end $$;

-- One row per department and per room type. Rows that are exactly the same become one; the copies are kept in baseline_undo.
do $$ declare r record; begin
  for r in select * from (values ('staffing_rules','department'),('pricing_rules','room_type')) v(t,c) loop
    execute format('with gone as (delete from public.%1$I x using public.%1$I o where o.%2$I=x.%2$I and o.ctid<x.ctid returning x.ctid c, to_jsonb(x) j)
      insert into baseline_undo.removed_rows select distinct on (c) %1$L, j from gone', r.t, r.c);
    if not exists (select 1 from pg_index i where i.indrelid=('public.'||r.t)::regclass and i.indisunique and i.indpred is null and i.indnkeyatts=1
        and i.indkey[0]=(select attnum from pg_attribute where attrelid=i.indrelid and attname=r.c)) then
      execute format('alter table public.%I add constraint %I unique (%I)', r.t, r.t||'_one_'||r.c, r.c);
      insert into baseline_undo.added values ('constraint',r.t,r.t||'_one_'||r.c);
    end if; end loop; end $$;

-- guest_feedback -> feedback. A second run copies only rows that are not there yet.
do $$ declare n bigint; begin
  if to_regclass('public.guest_feedback') is null then return; end if;
  if not exists (select 1 from information_schema.columns where table_schema='public' and table_name='feedback' and column_name='imported_from') then
    alter table public.feedback add column imported_from text unique;
    insert into baseline_undo.added values ('column','feedback','imported_from');
  end if;
  execute $q$ insert into public.feedback(date,guest_name,rating,comment,sentiment,source,created_at,imported_from)
    select (j->>'date')::timestamp::date, j->>'guest_name', (j->>'rating')::numeric, coalesce(j->>'comment',''),
      -- The app knows three moods and three sources. An empty or unknown mood follows the rating, as in the form of the website.
      case when lower(trim(j->>'sentiment')) in ('positive','neutral','negative') then lower(trim(j->>'sentiment'))
        when (j->>'rating')::numeric>=4 then 'positive' when (j->>'rating')::numeric>=3 then 'neutral' else 'negative' end,
      case when lower(trim(j->>'source')) in ('email','survey','admin') then lower(trim(j->>'source')) else 'admin' end,
      (j->>'created_at')::timestamptz, 'guest_feedback '||coalesce(j->>'id', md5(j::text)||'-'||row_number() over (partition by j::text))
    from (select to_jsonb(g) j from public.guest_feedback g) x order by 1, j->>'created_at', j->>'id'
    on conflict (imported_from) do nothing $q$;
  get diagnostics n = row_count;
  raise notice '% rows copied from guest_feedback to feedback', n; end $$;
commit;
