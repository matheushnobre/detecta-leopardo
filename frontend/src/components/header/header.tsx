import Link from "next/link";

export default function Header() {
  return (
    <header className="bg-primary text-white">
      <div className="mx-auto flex h-16 items-center gap-8 px-4">
        <div className="flex w-full items-center">
          <Link href="/" className="text-lg font-bold">
            Detecta Leopardo
          </Link>

          <div className="ml-auto flex gap-4">
            <Link href="/add">Cadastrar</Link>
            <Link href="/list">Listar</Link>
            <Link href="/detect">Detectar</Link>
          </div>
        </div>
      </div>
    </header>
  );
}