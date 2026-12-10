# Local tool image for batch 41's P4: OpenSSL as Debian ships it, tcpdump, iproute2 (tc netem), and Argus with
# argus-clients built from their release tarballs. Argus is GPL-3.0: this image is built and used on this machine
# only, and is never pushed or shipped. Nothing from it goes into the project's images.
FROM debian:trixie-slim@sha256:62bd423aeee912639ca8ee681c2b762cb3e25137e0a92b20be455898a9f034ad
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates openssl tcpdump iproute2 procps ethtool \
      build-essential flex bison libpcap-dev libtirpc-dev zlib1g-dev perl pkg-config \
 && rm -rf /var/lib/apt/lists/*
COPY argus-5.0.4.tar.gz argus-clients-5.0.4.tar.gz /src/
RUN mkdir -p /src/argus /src/clients \
 && tar xzf /src/argus-5.0.4.tar.gz -C /src/argus --strip-components=1 \
 && tar xzf /src/argus-clients-5.0.4.tar.gz -C /src/clients --strip-components=1 \
 && cd /src/argus && ./configure --quiet && make -s -j2 && make -s install \
 && cd /src/clients && ./configure --quiet && make -s -j2 && make -s install \
 && rm -rf /src/argus /src/clients
