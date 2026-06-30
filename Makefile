CC = cc
CFLAGS = -std=c11 -D_GNU_SOURCE -Wall -Wextra -Ilib -O2
LDFLAGS = -lcurl -lpthread

SRC = src/main.c src/summarize.c lib/cJSON.c

llmtree: $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDFLAGS)

clean:
	rm -f llmtree

.PHONY: clean
