import { useEffect, useId, useState } from "react";

export type SelectOption = { value: string; label: string; description?: string };

export default function SearchableSelect({ label, options, value, onChange }: {
  label: string;
  options: SelectOption[];
  value: string;
  onChange: (value: string) => void;
}) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(-1);
  const selected = options.find((option) => option.value === value);
  const terms = query.toLowerCase().trim().split(/\s+/);
  const matches = options.filter((option) => {
    const searchable = `${option.label} ${option.value} ${option.description ?? ""}`.toLowerCase();
    return terms.every((term) => searchable.includes(term));
  });
  const activeId = open && matches[active] ? `${id}-${active}` : undefined;

  useEffect(() => {
    if (activeId) document.getElementById(activeId)?.scrollIntoView?.({ block: "nearest" });
  }, [activeId]);

  function choose(option: SelectOption) {
    onChange(option.value);
    setOpen(false);
  }

  return <div className="searchable-select">
    <label htmlFor={id}>{label}</label>
    <input id={id} role="combobox" aria-autocomplete="list" aria-expanded={open}
      aria-controls={`${id}-options`} aria-activedescendant={activeId}
      placeholder="Choose or search…" autoComplete="off"
      value={open ? query : selected?.label ?? ""}
      onFocus={() => { setQuery(""); setActive(-1); setOpen(true); }}
      onClick={() => { if (!open) { setQuery(""); setActive(-1); setOpen(true); } }}
      onBlur={() => setOpen(false)}
      onChange={(event) => { setQuery(event.target.value); setActive(0); setOpen(true); }}
      onKeyDown={(event) => {
        if (event.key === "Escape") setOpen(false);
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          if (!open) { setQuery(""); setActive(0); setOpen(true); return; }
          const next = event.key === "ArrowDown" ? active + 1 : active - 1;
          setActive(Math.max(0, Math.min(matches.length - 1, next)));
        }
        if (event.key === "Enter" && open && matches[active]) {
          event.preventDefault();
          choose(matches[active]);
        }
      }} />
    <ul id={`${id}-options`} role="listbox" aria-label={label} hidden={!open}>
      {matches.map((option, index) => <li id={`${id}-${index}`} key={option.value}
        role="option" aria-selected={option.value === value} data-active={index === active}
        onMouseDown={(event) => event.preventDefault()} onClick={() => choose(option)}>
        <span>{option.label}</span>
        {option.description && <small>{option.description}</small>}
      </li>)}
    </ul>
    {open && !matches.length && <p role="status">No matching options.</p>}
  </div>;
}
