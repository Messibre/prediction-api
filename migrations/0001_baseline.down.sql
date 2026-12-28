-- Takes back what 0001 added. The tables stay closed to the public key, on purpose. Tables that hold rows written later are kept, and a message says so.
begin;
do $$ declare r record; n bigint; begin
  if to_regclass('baseline_undo.added') is null then raise notice 'Nothing to take back.'; return; end if;
  if exists (select 1 from baseline_undo.added where tbl='feedback' and name='imported_from') then
    delete from public.feedback where imported_from is not null; -- guest_feedback still has the originals
  end if;
  for r in select * from baseline_undo.added where what='constraint' loop
    execute format('alter table public.%I drop constraint if exists %I', r.tbl, r.name); end loop;
  for r in select * from baseline_undo.added where what='column' loop
    execute format('alter table public.%I drop column if exists %I', r.tbl, r.name); end loop;
  for r in select tbl, old_row from baseline_undo.removed_rows loop
    execute format('insert into public.%1$I select * from jsonb_populate_record(null::public.%1$I,$1)', r.tbl) using r.old_row; end loop;
  for r in select * from baseline_undo.added where what='may be empty' loop
    execute format('select count(*) from public.%I where %I is null', r.tbl, r.name) into n;
    if n=0 then execute format('alter table public.%I alter column %I set not null', r.tbl, r.name);
    else raise notice '%.% may stay empty, because % rows are empty now.', r.tbl, r.name, n; end if; end loop;
  -- staff_schedule points to staff, so staff goes last.
  for r in select tbl from baseline_undo.added where what='table' order by tbl='staff' loop
    execute format('select count(*) from public.%I', r.tbl) into n;
    if n=0 and not exists (select 1 from pg_constraint c where c.confrelid=('public.'||r.tbl)::regclass) then execute format('drop table public.%I', r.tbl);
    else raise notice 'Table % is kept (% rows).', r.tbl, n; end if; end loop;
end $$;
drop schema if exists baseline_undo cascade;
commit;
