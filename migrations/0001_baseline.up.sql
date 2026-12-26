-- 0001 BASELINE: the tables the live database should already have.
-- This was worked out from the code. It is a GUESS: compare it with the live
-- database using scripts/check_schema.sql before you run anything else.
-- "if not exists" means it changes nothing where a table already exists.
begin;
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
commit;
