import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from "react";

/**
 * Searchable dropdown (button + popover with a filter input and an ARIA listbox).
 * Keyboard: Enter/Space/ArrowDown opens; type to filter; arrows / Home / End move; Enter selects; Escape closes.
 */
export function ExamplePicker({ ids, value, onChange, label = "Example" }: {
  ids: string[];
  value: string | null;
  onChange: (id: string) => void;
  label?: string;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const uid = useId();

  const items = useMemo(() => {
    const q = query.trim().toLowerCase().replace(/^slice\s*/, "");
    return q ? ids.filter((id) => id.toLowerCase().replace("slice ", "").includes(q)) : ids;
  }, [ids, query]);

  const openMenu = () => {
    setQuery("");
    setActive(Math.max(0, value ? ids.indexOf(value) : 0));
    setOpen(true);
  };
  const close = (refocus = true) => {
    setOpen(false);
    if (refocus) triggerRef.current?.focus();
  };
  const choose = (id: string) => {
    onChange(id);
    close();
  };

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);
  useEffect(() => setActive(0), [query]);
  useEffect(() => {
    if (!open) return;
    const el = listRef.current?.querySelector<HTMLElement>(`[data-index="${active}"]`);
    el?.scrollIntoView({ block: "nearest" });
  }, [active, open, items]);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) close(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);

  const onListKey = (e: KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((a) => Math.min(items.length - 1, a + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((a) => Math.max(0, a - 1));
    } else if (e.key === "Home") {
      e.preventDefault();
      setActive(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setActive(items.length - 1);
    } else if (e.key === "PageDown") {
      e.preventDefault();
      setActive((a) => Math.min(items.length - 1, a + 8));
    } else if (e.key === "PageUp") {
      e.preventDefault();
      setActive((a) => Math.max(0, a - 8));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (items[active]) choose(items[active]);
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    } else if (e.key === "Tab") {
      close(false);
    }
  };

  const listId = `${uid}-list`;
  return (
    <div className="dropdown" ref={wrapRef}>
      <button
        ref={triggerRef}
        type="button"
        className="dropdown-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-label={`${label}: ${value ?? "none"}`}
        onClick={() => (open ? close() : openMenu())}
        onKeyDown={(e) => {
          if (!open && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
            e.preventDefault();
            openMenu();
          }
        }}
        disabled={ids.length === 0}
      >
        <span>{value ?? "No examples"}</span>
        <span className="chevron" aria-hidden="true" />
      </button>
      {open && (
        <div className="dropdown-menu">
          <input
            ref={inputRef}
            className="dropdown-search"
            type="text"
            inputMode="numeric"
            placeholder="Type a number, e.g. 42"
            aria-label="Filter examples by number"
            role="combobox"
            aria-expanded="true"
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={items[active] ? `${uid}-opt-${active}` : undefined}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onListKey}
          />
          <ul ref={listRef} id={listId} role="listbox" className="listbox" aria-label={label}>
            {items.length === 0 && <li className="listbox-empty" role="presentation">No matching examples</li>}
            {items.map((id, i) => (
              <li
                key={id}
                id={`${uid}-opt-${i}`}
                data-index={i}
                role="option"
                aria-selected={id === value}
                data-active={i === active}
                onMouseMove={() => setActive(i)}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => choose(id)}
              >
                {id}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
