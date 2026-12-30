import { useMemo, useState, type ReactNode } from "react";
import { useRequest } from "../hooks/useRequest";
import { getVariants } from "../services/api";
import { VariantContext } from "./variant";

export function VariantProvider({ children }: { children: ReactNode }) {
  const [selected, setSelected] = useState("review1_anchor");
  const request = useRequest(getVariants);

  const value = useMemo(() => {
    const variants = request.status === "ready" ? request.data.variants : [];
    const activeDescriptor = variants.find((v) => v.id === selected) ?? variants[0] ?? null;
    return {
      selected,
      setSelected,
      variants,
      activeDescriptor,
      loaded: request.status === "ready",
    };
  }, [request, selected]);

  return <VariantContext value={value}>{children}</VariantContext>;
}
