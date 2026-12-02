"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
    AlertCircle,
    Calendar,
    Camera,
    ChevronLeft,
    ChevronRight,
    ImageOff,
    Loader2,
    PlusCircle,
    RefreshCw,
    Search,
    X,
} from "lucide-react";

import { LeopardListItem } from "@/models/Leopard";
import { getLeopardImageUrl, listLeopards } from "@/services/list_leopards";

const PAGE_SIZE = 12;

function formatDate(dateString: string | null): string {
    if (!dateString) return "Data não disponível";
    const parsed = new Date(dateString);
    if (Number.isNaN(parsed.getTime())) return "Data não disponível";

    return new Intl.DateTimeFormat("pt-BR", {
        dateStyle: "short",
        timeStyle: "short",
    }).format(parsed);
}

interface LeopardCardProps {
    leopard: LeopardListItem;
}

function LeopardCard({ leopard }: LeopardCardProps) {
    const [imageError, setImageError] = useState(false);
    const primaryImage = leopard.images[0];
    const imageUrl = primaryImage ? getLeopardImageUrl(primaryImage.image_path) : "";

    return (
        <article className="flex flex-col overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm transition hover:border-primary/40 hover:shadow-md">
            <div className="relative aspect-[4/3] w-full bg-gray-100">
                {imageUrl && !imageError ? (
                    /* eslint-disable-next-line @next/next/no-img-element */
                    <img
                        src={imageUrl}
                        alt={
                            leopard.name
                                ? `Leopardo ${leopard.name} (${leopard.code})`
                                : `Leopardo ${leopard.code}`
                        }
                        onError={() => setImageError(true)}
                        className="h-full w-full object-cover"
                    />
                ) : (
                    <div className="flex h-full w-full flex-col items-center justify-center gap-2 text-gray-400">
                        <ImageOff size={28} />
                        <span className="text-xs">Sem imagem disponível</span>
                    </div>
                )}

                <span className="absolute left-3 top-3 rounded-lg bg-primary px-2.5 py-1 font-mono text-xs font-semibold text-white shadow">
                    {leopard.code}
                </span>

                <span className="absolute bottom-3 right-3 inline-flex items-center gap-1 rounded-full bg-black/70 px-2.5 py-1 text-xs font-medium text-white backdrop-blur-xs">
                    <Camera size={13} />
                    {leopard.image_count}{" "}
                    {leopard.image_count === 1 ? "foto" : "fotos"}
                </span>
            </div>

            <div className="flex flex-1 flex-col gap-2 p-4">
                <div>
                    <h2 className="truncate text-base font-bold text-gray-900">
                        {leopard.name || "Sem nome informado"}
                    </h2>
                    <p className="truncate text-sm italic text-gray-600">
                        {leopard.species}
                    </p>
                </div>

                <div className="mt-auto flex items-center gap-1.5 pt-2 text-xs text-gray-500">
                    <Calendar size={14} className="shrink-0" />
                    <span>{formatDate(leopard.created_at)}</span>
                </div>
            </div>
        </article>
    );
}

export default function ListLeopardsPage() {
    const [items, setItems] = useState<LeopardListItem[]>([]);
    const [total, setTotal] = useState(0);

    const [searchInput, setSearchInput] = useState("");
    const [activeSearch, setActiveSearch] = useState("");
    const [offset, setOffset] = useState(0);
    const [refreshTick, setRefreshTick] = useState(0);

    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        const controller = new AbortController();

        async function loadLeopards() {
            try {
                const response = await listLeopards({
                    search: activeSearch || undefined,
                    limit: PAGE_SIZE,
                    offset,
                    signal: controller.signal,
                });

                if (!controller.signal.aborted) {
                    setItems(response.items);
                    setTotal(response.total);
                    setError(null);
                }
            } catch (err) {
                if (err instanceof DOMException && err.name === "AbortError") {
                    return;
                }
                if (!controller.signal.aborted) {
                    setError(
                        err instanceof Error
                            ? err.message
                            : "Erro ao carregar a lista de leopardos."
                    );
                }
            } finally {
                if (!controller.signal.aborted) {
                    setLoading(false);
                }
            }
        }

        loadLeopards();

        return () => controller.abort();
    }, [activeSearch, offset, refreshTick]);

    function handleRefresh() {
        setLoading(true);
        setError(null);
        setRefreshTick((prev) => prev + 1);
    }

    function handleSearchSubmit(event: React.FormEvent<HTMLFormElement>) {
        event.preventDefault();
        setLoading(true);
        setError(null);
        setOffset(0);
        setActiveSearch(searchInput.trim());
        setRefreshTick((prev) => prev + 1);
    }

    function clearSearch() {
        setSearchInput("");
        setLoading(true);
        setError(null);
        setActiveSearch("");
        setOffset(0);
        setRefreshTick((prev) => prev + 1);
    }

    function goToOffset(nextOffset: number) {
        setLoading(true);
        setError(null);
        setOffset(nextOffset);
    }

    const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
    const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    const rangeStart = total === 0 ? 0 : offset + 1;
    const rangeEnd = Math.min(offset + items.length, total);

    return (
        <main className="w-full bg-background p-6">
            <div className="mx-auto flex w-full max-w-5xl flex-col gap-6">
                <section className="space-y-6 rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
                    <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                        <div className="space-y-1">
                            <div className="flex items-center gap-3">
                                <h1 className="text-xl font-bold text-gray-900">
                                    Leopardos cadastrados
                                </h1>
                                <span className="rounded-full bg-primary/10 px-3 py-0.5 text-xs font-semibold text-primary">
                                    {total} {total === 1 ? "registro" : "registros"}
                                </span>
                            </div>
                            <p className="text-sm text-gray-500">
                                Consulte os indivíduos catalogados no sistema e suas
                                imagens registradas.
                            </p>
                        </div>

                        <div className="flex flex-wrap items-center gap-2">
                            <button
                                type="button"
                                onClick={handleRefresh}
                                disabled={loading}
                                className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-gray-300 bg-white px-4 py-2.5 text-sm font-semibold text-gray-700 transition hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50"
                            >
                                <RefreshCw
                                    size={16}
                                    className={loading ? "animate-spin" : ""}
                                />
                                Atualizar
                            </button>

                            <Link
                                href="/add"
                                className="inline-flex items-center gap-2 rounded-xl bg-primary px-4 py-2.5 text-sm font-semibold text-white transition hover:brightness-95"
                            >
                                <PlusCircle size={17} />
                                Cadastrar leopardo
                            </Link>
                        </div>
                    </div>

                    <form
                        onSubmit={handleSearchSubmit}
                        className="flex flex-col gap-2 sm:flex-row"
                    >
                        <div className="relative flex-1">
                            <Search
                                size={18}
                                className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-gray-400"
                            />
                            <input
                                type="text"
                                value={searchInput}
                                onChange={(e) => setSearchInput(e.target.value)}
                                placeholder="Buscar por código, nome ou espécie..."
                                aria-label="Buscar leopardos"
                                className="w-full rounded-xl border border-gray-300 bg-white py-2.5 pl-10 pr-10 text-sm text-gray-900 outline-none transition placeholder:text-gray-400 focus:border-primary focus:ring-2 focus:ring-primary/20"
                            />
                            {searchInput && (
                                <button
                                    type="button"
                                    onClick={clearSearch}
                                    aria-label="Limpar busca"
                                    className="absolute right-3 top-1/2 -translate-y-1/2 cursor-pointer text-gray-400 transition hover:text-gray-600"
                                >
                                    <X size={17} />
                                </button>
                            )}
                        </div>

                        <button
                            type="submit"
                            disabled={loading}
                            className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl bg-primary px-5 py-2.5 text-sm font-semibold text-white transition hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-50"
                        >
                            Buscar
                        </button>
                    </form>

                    {error && (
                        <div
                            role="alert"
                            className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-red-700 sm:flex-row sm:items-center sm:justify-between"
                        >
                            <div className="flex items-start gap-3">
                                <AlertCircle size={20} className="mt-0.5 shrink-0" />
                                <p className="text-sm font-medium">{error}</p>
                            </div>
                            <button
                                type="button"
                                onClick={handleRefresh}
                                className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-700 transition hover:bg-red-100"
                            >
                                Tentar novamente
                            </button>
                        </div>
                    )}

                    {loading ? (
                        <div className="flex min-h-56 flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-gray-200 bg-gray-50 p-8 text-gray-500">
                            <Loader2 size={28} className="animate-spin text-primary" />
                            <p className="text-sm font-medium">
                                Carregando leopardos cadastrados...
                            </p>
                        </div>
                    ) : !error && items.length === 0 ? (
                        <div className="flex min-h-56 flex-col items-center justify-center gap-4 rounded-xl border border-dashed border-gray-300 bg-gray-50 p-8 text-center">
                            <div className="space-y-1">
                                <p className="text-base font-semibold text-gray-800">
                                    {activeSearch
                                        ? "Nenhum leopardo encontrado"
                                        : "Nenhum leopardo cadastrado ainda"}
                                </p>
                                <p className="text-sm text-gray-500">
                                    {activeSearch
                                        ? `Não encontramos resultados para "${activeSearch}".`
                                        : "Cadastre o primeiro indivíduo para começar a montar o catálogo."}
                                </p>
                            </div>

                            {activeSearch ? (
                                <button
                                    type="button"
                                    onClick={clearSearch}
                                    className="cursor-pointer rounded-xl border border-gray-300 bg-white px-4 py-2 text-sm font-semibold text-gray-700 transition hover:bg-gray-100"
                                >
                                    Limpar busca
                                </button>
                            ) : (
                                <Link
                                    href="/add"
                                    className="inline-flex items-center gap-2 rounded-xl bg-primary px-4 py-2.5 text-sm font-semibold text-white transition hover:brightness-95"
                                >
                                    <PlusCircle size={17} />
                                    Cadastrar leopardo
                                </Link>
                            )}
                        </div>
                    ) : (
                        !error && (
                            <>
                                <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
                                    {items.map((leopard) => (
                                        <LeopardCard
                                            key={leopard.id}
                                            leopard={leopard}
                                        />
                                    ))}
                                </div>

                                {total > PAGE_SIZE && (
                                    <div className="flex flex-col items-center justify-between gap-3 border-t border-gray-200 pt-4 text-sm text-gray-600 sm:flex-row">
                                        <span>
                                            Mostrando {rangeStart}–{rangeEnd} de{" "}
                                            {total}
                                        </span>

                                        <div className="flex items-center gap-2">
                                            <button
                                                type="button"
                                                disabled={offset === 0}
                                                onClick={() =>
                                                    goToOffset(
                                                        Math.max(0, offset - PAGE_SIZE)
                                                    )
                                                }
                                                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm font-medium text-gray-700 transition hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
                                            >
                                                <ChevronLeft size={16} />
                                                Anterior
                                            </button>

                                            <span className="px-2 text-xs font-semibold text-gray-700">
                                                Página {currentPage} de {totalPages}
                                            </span>

                                            <button
                                                type="button"
                                                disabled={offset + PAGE_SIZE >= total}
                                                onClick={() =>
                                                    goToOffset(offset + PAGE_SIZE)
                                                }
                                                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm font-medium text-gray-700 transition hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
                                            >
                                                Próxima
                                                <ChevronRight size={16} />
                                            </button>
                                        </div>
                                    </div>
                                )}
                            </>
                        )
                    )}
                </section>
            </div>
        </main>
    );
}
