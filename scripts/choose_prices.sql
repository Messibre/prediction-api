-- Several price rows for one room type: keep ONE for each. Run this before migration 0001.
-- 1. Write the ids you want to keep in the next line. The numbers here are only an EXAMPLE.
-- 2. Run the whole file. At the end you see the rows that are left.
-- The other rows are not lost: they go to baseline_undo.removed_rows, and 0001_baseline.down.sql puts them back.
-- If the ids do not give exactly one row for each room type, it stops and changes nothing.
begin;
create temp table keep_ids on commit drop as select unnest(array[ 1, 2, 3 ])::text as id;

do $$ declare wrong text; begin
  select string_agg(format('%s: %s chosen (ids %s)', room_type, n, ids),'; ') into wrong from (
    select p.room_type, count(k.id) n, string_agg(p.id::text,', ' order by p.id) ids
    from public.pricing_rules p left join keep_ids k on k.id=p.id::text group by p.room_type) x where n<>1;
  if wrong is not null then raise exception 'Nothing was changed. Choose exactly one id for each room type. %', wrong; end if; end $$;
create schema if not exists baseline_undo;
create table if not exists baseline_undo.removed_rows (tbl text not null, old_row jsonb not null);
with gone as (delete from public.pricing_rules p where p.id::text not in (select id from keep_ids) returning to_jsonb(p) j)
  insert into baseline_undo.removed_rows select 'pricing_rules', j from gone;
commit;
select * from public.pricing_rules order by room_type;
