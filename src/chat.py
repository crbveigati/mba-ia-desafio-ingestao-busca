import sys

from search import search_prompt


def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    # Modo nao interativo: python src/chat.py "sua pergunta"
    if len(sys.argv) > 1:
        perguntas = [" ".join(sys.argv[1:])]
        interativo = False
    else:
        perguntas = None
        interativo = True
        print("Faça sua pergunta (digite 'sair' para encerrar):")

    while True:
        if interativo:
            try:
                pergunta = input("\nPERGUNTA: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not pergunta:
                continue
            if pergunta.lower() in ("sair", "exit", "quit"):
                break
        else:
            if not perguntas:
                break
            pergunta = perguntas.pop(0)
            print(f"PERGUNTA: {pergunta}")
        try:
            print(f"RESPOSTA: {chain(pergunta)}")
        except Exception as e:  # noqa: BLE001
            print(f"ERRO: {type(e).__name__}: {e}")
            if not interativo:
                sys.exit(1)


if __name__ == "__main__":
    main()
